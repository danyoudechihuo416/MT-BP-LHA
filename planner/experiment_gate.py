"""
planner/experiment_gate.py
--------------------------
The one place that decides whether a configuration is allowed to be a formal
Stage 9 / Stage 10 experiment.

Stage      : 8.5 (decision), 9 (enforcement)
Status     : IMPLEMENTED.

`planner.astar.state_key_mode` defaults to `legacy_voxel` and must keep doing
so: every published Stage-4 expansion count, runtime and path cost was measured
under it, and flipping the global default would silently restate them.

But `legacy_voxel` is not a complete Markov state while `w_turn > 0` -- Stage 8.5
measured it returning sub-optimal paths on 38 of 100 scenarios -- so no formal
Stage 9 or Stage 10 result may be produced under it.

Those two facts pull in opposite directions, and a convention would not hold
them apart. Stage 7.4-A is the precedent: "do not score the held-out split" was
a convention, and all twelve sweep runs scored it anyway. So this is a
mechanism. A formal entry point calls `assert_experiment_state_key()`, which
raises unless the config says `voxel_heading` -- or unless the caller has
explicitly asked for a legacy ABLATION, in writing, in the config.

There is deliberately no silent fallback and no "warn and continue". A run that
cannot be trusted should fail, not produce a number somebody later quotes.
"""

from __future__ import annotations

from typing import Any, Mapping

__all__ = [
    "DEFAULT_EXPANSION_CAP",
    "EXPANSION_CAP_KEY",
    "FORMAL_STATE_KEY_MODE",
    "LEGACY_ABLATION_KEY",
    "assert_experiment_state_key",
    "expansion_cap",
    "experiment_state_key",
    "is_legacy_ablation",
    "set_expansion_cap",
]

#: The only state key a formal Stage 9 / Stage 10 result may be produced under.
FORMAL_STATE_KEY_MODE = "voxel_heading"

#: Config path that opts a run out, for the express purpose of an ablation.
LEGACY_ABLATION_KEY = "planner.astar.legacy_ablation"

#: The ONLY config path `AStar3D.from_config` reads the expansion budget from.
EXPANSION_CAP_KEY = "planner.common.max_expansions"

#: What `AStar3D.from_config` falls back to when that key is absent.
DEFAULT_EXPANSION_CAP = 400_000


def _astar_block(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return dict((cfg.get("planner", {}) or {}).get("astar", {}) or {})


def experiment_state_key(cfg: Mapping[str, Any]) -> str:
    return str(_astar_block(cfg).get("state_key_mode", "legacy_voxel"))


def is_legacy_ablation(cfg: Mapping[str, Any]) -> bool:
    """True only when the config explicitly declares itself an ablation.

    Deliberately strict about the value: `True` only, not "true", not 1, not any
    truthy string. An ablation flag that can be set by accident is not a flag.
    """
    return _astar_block(cfg).get("legacy_ablation", False) is True


def assert_experiment_state_key(cfg: Mapping[str, Any], stage: str) -> str:
    """Refuse to run a formal experiment under an incomplete search state.

    Returns the mode that will be used, so a caller can log it rather than
    re-derive it. Raises `PermissionError` -- not `ValueError` -- because this is
    a question of what a run is *allowed* to do, and it should read that way in a
    traceback.
    """
    mode = experiment_state_key(cfg)
    if mode == FORMAL_STATE_KEY_MODE:
        return mode

    if is_legacy_ablation(cfg):
        if mode != "legacy_voxel":
            raise PermissionError(
                f"{stage}: `{LEGACY_ABLATION_KEY}: true` selects the legacy "
                f"ablation, but `state_key_mode` is {mode!r}. An ablation must "
                "name the mode it is ablating."
            )
        return mode

    raise PermissionError(
        f"{stage} requires `planner.astar.state_key_mode: "
        f"{FORMAL_STATE_KEY_MODE}`, found {mode!r}.\n"
        "  Why: with w_turn > 0 the incoming heading is part of the Markov "
        "state. Stage 8.5 measured `legacy_voxel` returning a sub-optimal path "
        "on 38 of 100 scenarios, so a result produced under it is not a result.\n"
        "  The global default stays `legacy_voxel` on purpose, to keep the "
        "published Stage-4 numbers reproducible. Formal runs opt in:\n"
        "    python main.py <command> --set planner.astar.state_key_mode=voxel_heading\n"
        f"  To run the legacy case AS AN ABLATION, set `{LEGACY_ABLATION_KEY}: "
        "true` as well. There is no silent fallback."
    )


# --------------------------------------------------------------------------- #
# the expansion budget
# --------------------------------------------------------------------------- #
# `AStar3D.from_config` reads the cap from `planner.common.max_expansions` and
# from nowhere else. `planner.astar.max_expansions` has NO reader anywhere in
# this repository, so writing it is silently inert.
#
# That went unnoticed for six stages because every profiler wrote the same
# 400 000 the common default already held: the effective cap was correct by
# coincidence, and no historical number depends on the dead key. The first run
# that tried to actually RAISE the cap -- Stage 12-D's 8 000 000-expansion exact
# reference -- was ignored, the search stopped at 400 000, and the audit
# reported a promotion failure that was really a harness defect.
#
# So: one setter, and a test that refuses the dead key.


def set_expansion_cap(cfg: dict[str, Any], cap: int) -> int:
    """Write the expansion budget where the planner will actually read it.

    Returns the cap, so a caller can record the value it set rather than the
    value it hoped it set.
    """
    cap = int(cap)
    if cap <= 0:
        raise ValueError(f"expansion cap must be positive, got {cap}")
    planner = cfg.setdefault("planner", {})
    planner.setdefault("common", {})["max_expansions"] = cap

    # A stale inert write left beside the live one is worse than none: it reads
    # like the effective cap and is not. Remove it rather than let the two
    # disagree silently.
    astar = planner.get("astar")
    if isinstance(astar, dict):
        astar.pop("max_expansions", None)
    return cap


def expansion_cap(cfg: Mapping[str, Any]) -> int:
    """The cap `AStar3D.from_config` will use for this config."""
    common = (cfg.get("planner", {}) or {}).get("common", {}) or {}
    return int(common.get("max_expansions", DEFAULT_EXPANSION_CAP))
