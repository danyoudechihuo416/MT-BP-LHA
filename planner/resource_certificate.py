"""
planner/resource_certificate.py
-------------------------------
Stage 12-B: the **certified resource-inactivity screen**.

An experimental candidate. It does **not** replace, retag or modify the frozen
`stage10-final-classical-planner`; it wraps it.

The idea
--------
The finite-battery problem is the relaxed (no-battery) problem plus constraints,
over the same graph and the same costs. So the relaxed optimum is a lower bound.
If that relaxed optimum happens to satisfy the battery constraints, it is also
optimal for the constrained problem, and the expensive resource-Pareto search can
be skipped **with a proof**, not with a heuristic.

    solve relaxed exactly  ->  P_u, J_u
    replay P_u under the authoritative energy accounting
        feasible      ->  return P_u; J_u = J*_finite   (Proposition 1)
        NOT feasible  ->  discard entirely, run the frozen Pareto search

The proof, its assumptions, and the places it would break are in
`docs/STAGE12B_RESOURCE_INACTIVITY_CERTIFICATE.md`. Two properties of THIS
codebase make the replay delicate, and both are handled here rather than
assumed:

**The constraint is per-prefix and non-monotone.** Feasibility is not "total
energy fits". At every node the search requires

    remaining >= reserve_total                                        (4)
    remaining - E_return_straightline(node -> home) >= reserve_total   (6)

and (6) depends on the node's distance from home, which rises and falls along a
path. So a final-node check does NOT imply the prefixes, and every prefix is
checked explicitly. (4) alone would be implied by the last node, because per-edge
energy is non-negative and `remaining` is therefore non-increasing -- but (6) is
the binding constraint and it is not monotone.

**The search does not price edges with `ConstraintChecker.edge_cost`.** It uses
the tabulated `_Primitive.energy(airspeed)` at mean endpoint wind, and that
tabulated number is what both the pruning and `PlanResult.energy_wh` are made of.
The replay therefore goes through `TransitionModel.step_energy`, the same
primitives, and `certify_relaxed_path` cross-checks its total against the
planner's own reported total. A mismatch is refused, never rounded away.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

__all__ = ["EnergyReplay", "ScreenResult", "replay_energy",
           "certify_relaxed_path", "RESOURCE_SAFE_SCREEN_MODES",
           "ENERGY_AGREEMENT_TOL_WH"]

#: The screen inherits the proved dynamic scope of resource dominance. There is
#: no `time_indexed` variant and this stage does not create one.
RESOURCE_SAFE_SCREEN_MODES: tuple[str, ...] = ("ignore", "swept_mask")

#: The replay must reproduce the planner's own reported total. This is a
#: consistency guard on the replay, not a physical tolerance: the two sums are
#: the same tabulated values added in the same order, so anything above
#: floating-point noise means the replay drifted from the search.
ENERGY_AGREEMENT_TOL_WH = 1e-9

#: The search prunes with `child_remaining < reserve_total - 1e-9`. The replay
#: uses the identical comparison so that a path sitting exactly on the reserve is
#: judged the same way by both.
RESERVE_EPSILON_WH = 1e-9


@dataclass
class EnergyReplay:
    """Per-prefix energy accounting for one candidate path."""

    feasible: bool
    total_energy_wh: float
    #: `remaining` after each node, index-aligned with the voxel path.
    remaining_wh: list[float] = field(default_factory=list)
    #: Index of the first node that failed, and which constraint failed there.
    first_violation_at: int | None = None
    first_violation_reason: str = ""
    #: Smallest slack over the whole path, against whichever bound binds. A
    #: negative value is the depth of the violation.
    min_slack_wh: float = float("inf")

    def as_dict(self) -> dict[str, Any]:
        return {
            "feasible": bool(self.feasible),
            "total_energy_wh": float(self.total_energy_wh),
            "nodes": len(self.remaining_wh),
            "first_violation_at": self.first_violation_at,
            "first_violation_reason": self.first_violation_reason,
            "min_slack_wh": (None if self.min_slack_wh == float("inf")
                             else float(self.min_slack_wh)),
        }


@dataclass
class ScreenResult:
    """What the screen did, and why."""

    #: The plan to use. `None` when even the relaxed problem has no path.
    result: Any = None
    accepted: bool = False
    fallback_used: bool = False
    relaxed_success: bool = False
    relaxed_cost: float | None = None
    relaxed_expanded: int = 0
    relaxed_runtime_s: float = 0.0
    fallback_expanded: int = 0
    fallback_runtime_s: float = 0.0
    replay: EnergyReplay | None = None
    reason: str = ""
    #: Stage 13-C: whether the replay used the full-leg predicate, and the two
    #: terminal terms it used. Recorded so a certificate can never be read as
    #: covering a predicate it did not test.
    full_leg_predicate: bool = False
    start_stub_wh: float = 0.0
    terminal_extra_wh: float = 0.0

    @property
    def total_expanded(self) -> int:
        return int(self.relaxed_expanded + self.fallback_expanded)

    @property
    def total_runtime_s(self) -> float:
        return float(self.relaxed_runtime_s + self.fallback_runtime_s)

    def as_dict(self) -> dict[str, Any]:
        return {
            "accepted": bool(self.accepted),
            "fallback_used": bool(self.fallback_used),
            "relaxed_success": bool(self.relaxed_success),
            "relaxed_cost": self.relaxed_cost,
            "relaxed_expanded": int(self.relaxed_expanded),
            "relaxed_runtime_s": float(self.relaxed_runtime_s),
            "fallback_expanded": int(self.fallback_expanded),
            "fallback_runtime_s": float(self.fallback_runtime_s),
            "total_expanded": self.total_expanded,
            "total_runtime_s": self.total_runtime_s,
            "replay": None if self.replay is None else self.replay.as_dict(),
            "reason": self.reason,
            "full_leg_predicate": bool(self.full_leg_predicate),
            "start_stub_wh": float(self.start_stub_wh),
            "terminal_extra_wh": float(self.terminal_extra_wh),
        }


# --------------------------------------------------------------------------- #
# the replay
# --------------------------------------------------------------------------- #
def replay_energy(
    transition: Any,
    checker: Any,
    path: Sequence[Sequence[int]],
    *,
    start_energy_wh: float,
    reserve_energy_wh: float,
    home_index: Sequence[int] | None = None,
    return_mass: float = 0.0,
) -> EnergyReplay:
    """Replay a voxel path under the planner's own energy accounting.

    Reproduces the search's per-edge transition exactly:

        remaining <- remaining - TransitionModel.step_energy(a, b)
        (4)  remaining >= reserve_total - 1e-9
        (6)  remaining - return_energy_estimate(b) >= reserve_total - 1e-9

    with `reserve_total = reserve_energy_wh + config.extra_reserve_wh`, the same
    `-1e-9` the search uses, and the same straight-line return bound. EVERY
    prefix is checked, because (6) is not monotone along a path.
    """
    voxels = [tuple(int(v) for v in node) for node in path]
    reserve_total = float(reserve_energy_wh) + float(checker.config.extra_reserve_wh)
    enforce_return = bool(checker.config.enforce_return) and home_index is not None
    home = tuple(int(v) for v in home_index) if home_index is not None else None

    remaining = float(start_energy_wh)
    replay = EnergyReplay(feasible=True, total_energy_wh=0.0,
                          remaining_wh=[remaining])

    def slack_at(voxel, left: float) -> tuple[float, str]:
        """Slack against whichever bound binds at this node."""
        reserve_slack = left - reserve_total
        if not enforce_return:
            return reserve_slack, "battery below reserve"
        needed = checker.return_energy_estimate(voxel, home, return_mass)
        return_slack = left - needed - reserve_total
        if return_slack <= reserve_slack:
            return return_slack, "return leg would breach the reserve"
        return reserve_slack, "battery below reserve"

    # The root is judged too: the search checks it with `node_feasible` before a
    # single edge is expanded, so a start state that is already below reserve
    # must not be certified.
    slack, reason = slack_at(voxels[0], remaining)
    replay.min_slack_wh = slack
    if slack < -RESERVE_EPSILON_WH:
        replay.feasible = False
        replay.first_violation_at = 0
        replay.first_violation_reason = f"start state: {reason}"

    for position in range(1, len(voxels)):
        a, b = voxels[position - 1], voxels[position]
        energy = float(transition.step_energy(a, b))
        replay.total_energy_wh += energy
        remaining -= energy
        replay.remaining_wh.append(remaining)

        slack, reason = slack_at(b, remaining)
        if slack < replay.min_slack_wh:
            replay.min_slack_wh = slack
        if slack < -RESERVE_EPSILON_WH and replay.feasible:
            replay.feasible = False
            replay.first_violation_at = position
            replay.first_violation_reason = reason

    return replay


# --------------------------------------------------------------------------- #
# the certificate
# --------------------------------------------------------------------------- #
def certify_relaxed_path(
    search: Any,
    relaxed: Any,
    *,
    mass: float,
    carrying: bool,
    start_energy_wh: float,
    reserve_energy_wh: float,
    home_world: Sequence[float] | None = None,
    return_mass: float | None = None,
) -> EnergyReplay:
    """Decide whether a relaxed-optimal plan is finite-battery feasible.

    `relaxed` is the `PlanResult` of the no-battery solve. Its voxel path is
    replayed; the replay's total is cross-checked against the planner's own
    reported `energy_wh`, and a disagreement REFUSES the certificate rather than
    being rounded away -- if the replay does not reproduce the search's own
    arithmetic, it is not evidence about the search's constraints.
    """
    checker = search.constraints
    transition = search.transition_model(mass=mass, carrying=carrying)

    path = getattr(relaxed, "path", None)
    if not path or len(path) < 2:
        return EnergyReplay(feasible=False, total_energy_wh=0.0,
                            first_violation_at=None,
                            first_violation_reason=(
                                "the relaxed plan has no traversable path"))

    home_index = None
    if home_world is not None and checker.config.enforce_return:
        snapped = checker.snap_to_flyable(
            search.map.world_to_index(np.asarray(home_world, dtype=np.float64)))
        home_index = None if snapped is None else tuple(int(v) for v in snapped)

    replay = replay_energy(
        transition, checker, path,
        start_energy_wh=start_energy_wh,
        reserve_energy_wh=reserve_energy_wh,
        home_index=home_index,
        return_mass=(mass if return_mass is None else float(return_mass)))

    reported = float(getattr(relaxed, "energy_wh", float("nan")))
    if np.isfinite(reported) and abs(replay.total_energy_wh - reported) > \
            ENERGY_AGREEMENT_TOL_WH:
        return EnergyReplay(
            feasible=False, total_energy_wh=replay.total_energy_wh,
            remaining_wh=replay.remaining_wh, first_violation_at=None,
            min_slack_wh=replay.min_slack_wh,
            first_violation_reason=(
                f"replay total {replay.total_energy_wh!r} disagrees with the "
                f"planner's reported {reported!r} by more than "
                f"{ENERGY_AGREEMENT_TOL_WH}; the replay is not reproducing the "
                "search's own accounting, so it certifies nothing"))
    return replay


# --------------------------------------------------------------------------- #
# the screen
# --------------------------------------------------------------------------- #
def certified_resource_inactivity_screen(
    planner: Any,
    origin: Sequence[float],
    target: Sequence[float],
    *,
    mass: float,
    carrying: bool,
    mission_state: Any,
    payload_weight: float = 0.0,
    start_energy_wh: float,
    reserve_energy_wh: float = 0.0,
    home: Sequence[float] | None = None,
    empty_mass: float | None = None,
    t0: float = 0.0,
    dynamic_mode: str | None = None,
) -> ScreenResult:
    """Try the certificate; fall back to the frozen Pareto planner if it fails.

    EXPERIMENTAL CANDIDATE. This is not wired into `PathPlanner.plan_leg`, and
    the `stage10-final-classical-planner` freeze is untouched -- adopting it is a
    separate decision that this stage does not take.

    Three outcomes, and only the first one skips work:

    * relaxed optimum exists and is finite-battery feasible -> **accepted**, and
      by Proposition 1 it is also the finite-battery optimum;
    * relaxed optimum exists and is NOT feasible -> discarded entirely, and the
      frozen resource-aware Pareto search runs. The relaxed path is never
      returned, never repaired, and never used to seed the fallback;
    * no path even without a battery -> the ordinary no-path result, unchanged.
    """
    effective = (dynamic_mode if dynamic_mode is not None
                 else planner.search.constraints.config.dynamic_collision_mode)
    if effective not in RESOURCE_SAFE_SCREEN_MODES:
        raise PermissionError(
            f"the certified resource-inactivity screen asks for "
            f"dynamic_mode={effective!r}, outside the proved scope "
            f"{RESOURCE_SAFE_SCREEN_MODES}. Refusing rather than falling back: "
            "the screen inherits resource dominance's dynamic scope and this "
            "stage does not extend it.")
    if start_energy_wh is None:
        raise ValueError(
            "there is no finite battery to certify; call the planner directly")

    shared = dict(mass=mass, carrying=carrying, mission_state=mission_state,
                  payload_weight=payload_weight,
                  reserve_energy_wh=reserve_energy_wh, home=home,
                  empty_mass=empty_mass, t0=t0, dynamic_mode=dynamic_mode)

    # Step 1 -- the same problem with the resource dimension removed.
    relaxed = planner.plan_leg(origin, target, start_energy_wh=None, **shared)
    out = ScreenResult(
        result=relaxed, relaxed_success=bool(relaxed.success),
        relaxed_expanded=int(relaxed.expanded_nodes),
        relaxed_runtime_s=float(relaxed.runtime_ms) / 1000.0)
    if not relaxed.success:
        out.reason = ("no path exists even without the battery constraint; the "
                      "finite-battery problem is infeasible too")
        return out
    out.relaxed_cost = float(getattr(relaxed.result, "cost", float("nan")))

    # Step 2 -- replay it under the authoritative accounting, every prefix.
    #
    # Stage 13-C: the replay must use the SAME full-leg predicate the production
    # planner now uses, or the certificate would certify something the planner
    # would refuse. Stage 12-B assumption A5 required exactly this to change
    # together with the constraint. The terms come from the planner's own single
    # definition, never recomputed here.
    lift_energy = 0.0
    terminal_extra = 0.0
    if getattr(planner, "full_leg_battery", False):
        lift_energy, _drop, terminal_extra = planner.terminal_energy_terms(
            origin, target, mass, carrying, home, empty_mass, t0)
    replay = certify_relaxed_path(
        planner.search, relaxed.result, mass=mass, carrying=carrying,
        start_energy_wh=float(start_energy_wh) - lift_energy,
        reserve_energy_wh=float(reserve_energy_wh) + terminal_extra,
        home_world=home,
        return_mass=(planner.energy_model.config.empty_mass
                     if empty_mass is None else float(empty_mass)))
    out.full_leg_predicate = bool(getattr(planner, "full_leg_battery", False))
    out.start_stub_wh = float(lift_energy)
    out.terminal_extra_wh = float(terminal_extra)
    out.replay = replay

    if replay.feasible:
        out.accepted = True
        out.reason = ("the relaxed optimum is finite-battery feasible, so by "
                      "Proposition 1 it is the finite-battery optimum")
        return out

    # Step 3 -- discard it and run the frozen finite-battery search.
    out.reason = (f"the relaxed optimum breaches the battery constraint at node "
                  f"{replay.first_violation_at} "
                  f"({replay.first_violation_reason}); falling back")
    fallback = planner.plan_leg(origin, target,
                                start_energy_wh=start_energy_wh, **shared)
    out.result = fallback
    out.fallback_used = True
    out.fallback_expanded = int(fallback.expanded_nodes)
    out.fallback_runtime_s = float(fallback.runtime_ms) / 1000.0
    return out
