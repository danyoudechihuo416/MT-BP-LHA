"""The expansion budget must be written where the planner reads it.

`AStar3D.from_config` reads `planner.common.max_expansions`. Nothing in this
repository reads `planner.astar.max_expansions`, so writing it is silently
inert -- and for six stages that went unnoticed, because every profiler wrote
the same 400 000 the common default already held. The effective cap was right
by coincidence.

The coincidence broke at Stage 12-D, whose exact reference needed a *raised*
cap. The write was ignored, the search stopped at 400 000, and the audit
reported a promotion failure that was really a harness defect.

These tests exist so the dead key cannot come back. They are deliberately about
the KEY, not the value: a wrong value is a visible mistake, a wrong key is not.
"""
from __future__ import annotations

import ast
import pathlib

import pytest
import yaml

from planner.experiment_gate import (DEFAULT_EXPANSION_CAP, EXPANSION_CAP_KEY,
                                     expansion_cap, set_expansion_cap)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

DEAD_KEYS = ("planner", "astar", "max_expansions")


def _subscript_chain(node: ast.AST) -> tuple[str, ...] | None:
    """`cfg["a"]["b"]["c"]` -> ("a", "b", "c"); anything else -> None."""
    chain: list[str] = []
    while isinstance(node, ast.Subscript):
        key = node.slice
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            return None
        chain.append(key.value)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return tuple(reversed(chain))


def _python_sources() -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for pkg in ("evaluation", "planner", "execution", "environment",
                "task_planning", "uav", "utils"):
        out.extend(sorted((PROJECT_ROOT / pkg).rglob("*.py")))
    out.append(PROJECT_ROOT / "main.py")
    return [p for p in out if p.is_file()]


def test_astar3d_reads_the_cap_from_planner_common() -> None:
    """Pin WHERE the planner looks. If this moves, the setter must move too.

    Source-level, because `AStar3D.from_config` needs a real voxel map and this
    assertion is about a config path, not about search behaviour. It reads the
    `max_expansions` entry of the kwargs dict `from_config` builds and checks it
    comes off the `common` block -- exactly the fact `set_expansion_cap`
    depends on.
    """
    tree = ast.parse(
        (PROJECT_ROOT / "planner" / "astar3d.py").read_text(encoding="utf-8"))
    sources: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if (isinstance(key, ast.Constant)
                    and key.value == "max_expansions"):
                sources.append(ast.unparse(value))
    assert sources, "from_config no longer builds a max_expansions kwarg"
    section, block, leaf = EXPANSION_CAP_KEY.split(".")
    assert section == "planner" and block == "common"
    for expr in sources:
        assert f"common.get('{leaf}'" in expr, (
            f"the cap is read from {expr!r}, not from the `common` block that "
            "set_expansion_cap writes")


def test_no_source_writes_the_dead_astar_key() -> None:
    """No `cfg["planner"]["astar"]["max_expansions"] = ...` anywhere.

    AST-based, not a substring grep: prose that *mentions* the dead key -- this
    docstring included -- must not trip the test, or the explanation of why the
    key is dead becomes the reason the test fails.
    """
    offenders: list[str] = []
    for path in _python_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if _subscript_chain(target) == DEAD_KEYS:
                    rel = path.relative_to(PROJECT_ROOT).as_posix()
                    offenders.append(f"{rel}:{node.lineno}")
    assert not offenders, (
        "these writes go to a key nothing reads, so the cap they set is "
        "silently ignored -- use planner.experiment_gate.set_expansion_cap: "
        + ", ".join(offenders))


def test_setter_writes_the_live_key_and_removes_the_dead_one() -> None:
    cfg: dict = {"planner": {"astar": {"max_expansions": 999,
                                       "state_key_mode": "voxel_heading"}}}
    assert set_expansion_cap(cfg, 8_000_000) == 8_000_000
    assert cfg["planner"]["common"]["max_expansions"] == 8_000_000
    # the inert write is cleared, so the two can never disagree in a record
    assert "max_expansions" not in cfg["planner"]["astar"]
    # and nothing else in the astar block is disturbed
    assert cfg["planner"]["astar"]["state_key_mode"] == "voxel_heading"


def test_setter_refuses_a_non_positive_cap() -> None:
    with pytest.raises(ValueError):
        set_expansion_cap({}, 0)


def test_expansion_cap_reports_what_the_planner_will_use() -> None:
    assert expansion_cap({}) == DEFAULT_EXPANSION_CAP
    cfg: dict = {}
    set_expansion_cap(cfg, 4242)
    assert expansion_cap(cfg) == 4242

    # The two fallbacks must agree, or a config with no cap at all means one
    # thing to the reporter and another to the search.
    tree = ast.parse(
        (PROJECT_ROOT / "planner" / "astar3d.py").read_text(encoding="utf-8"))
    defaults = [
        node.args[1].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
        and len(node.args) == 2
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "max_expansions"
        and isinstance(node.args[1], ast.Constant)
    ]
    assert defaults, "from_config no longer supplies a literal cap fallback"
    assert set(defaults) == {DEFAULT_EXPANSION_CAP}


def test_the_migration_did_not_move_any_historical_cap() -> None:
    """Every migrated call site still sets exactly 400 000.

    The point of the migration was to change the KEY, not the value. Each of
    those runs already had an effective cap of 400 000 -- it came from the
    `planner.common` default rather than from their own inert write -- so no
    published expansion count, solve rate or runtime moves.
    """
    from evaluation.stage11a_manifest import MAX_EXPANSIONS as stage11a
    from evaluation.stage10b_validation_manifest import (
        MAX_EXPANSIONS as stage10b)

    assert stage11a == DEFAULT_EXPANSION_CAP
    assert stage10b == DEFAULT_EXPANSION_CAP

    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    assert expansion_cap(cfg) == DEFAULT_EXPANSION_CAP
