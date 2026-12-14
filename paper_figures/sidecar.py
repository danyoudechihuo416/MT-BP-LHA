"""
paper_figures/sidecar.py
------------------------
Provenance sidecars for generated spatial figures.

Every image gets a JSON sidecar recording where its content came from, so a
figure can never drift loose from the frozen record it illustrates. The
classification field is mandatory and has exactly three legal values.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

#: The only legal classifications.
ENVIRONMENT_RENDER = "ENVIRONMENT_RENDER"
FROZEN_SCENARIO_REPLAY = "FROZEN_SCENARIO_REPLAY"
ILLUSTRATIVE_REPLAY = "ILLUSTRATIVE_REPLAY"
CLASSIFICATIONS = (ENVIRONMENT_RENDER, FROZEN_SCENARIO_REPLAY,
                   ILLUSTRATIVE_REPLAY)


def render_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                              # pragma: no cover
        return "unknown"


def write(stem: Path, *, purpose: str, classification: str,
          files: dict[str, str], cities: list[str],
          scenarios: list[dict[str, Any]] | None = None,
          source_caches: dict[str, Any] | None = None,
          allocator: dict[str, Any] | None = None,
          planner: dict[str, Any] | None = None,
          path_geometry_replayed: bool = False,
          summary_consistency: dict[str, Any] | None = None,
          selection_rule: str = "",
          render_parameters: dict[str, Any] | None = None,
          notes: list[str] | None = None) -> Path:
    if classification not in CLASSIFICATIONS:
        raise ValueError("illegal classification: %r" % classification)
    payload = {
        "figure_files": files,
        "figure_stem": stem.name,
        "purpose": purpose,
        "classification": classification,
        "cities": cities,
        "scenarios": scenarios or [],
        "source_caches": source_caches or {},
        "allocator": allocator,
        "planner": planner,
        "path_geometry_replayed": bool(path_geometry_replayed),
        "summary_consistency_checked": summary_consistency is not None,
        "summary_consistency": summary_consistency,
        "selection_rule": selection_rule,
        "render_parameters": render_parameters or {},
        "render_commit": render_commit(),
        "network_access": "none -- a guard raises on any HTTP call",
        "scientific_source_modified": False,
        "notes": notes or [],
    }
    target = stem.with_suffix(".provenance.json")
    target.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return target
