"""
paper_figures/render_mission.py
-------------------------------
Figure B: a multi-UAV real-city mission, replayed from the frozen Stage 15
final-test infrastructure.
Figure C: one certified delivery leg from that same replay.

Why a replay is legitimate here, and only here: no frozen record in this project
stores path geometry, so a route figure cannot be drawn from a record at all.
What makes the replay sound is that the core scientific source at HEAD is
byte-identical to the commit that produced the frozen result (`git diff` over
planner / task_planning / execution / environment / uav / utils / configs /
main.py between the final-experiment commit and HEAD is empty), the scenario is
deterministic in its registered ordinal, and allocator inference runs on CPU.

Every replayed episode is checked against the frozen record for that ordinal and
arm BEFORE its figure is accepted. A replay that does not reproduce the frozen
summary within tolerance is still rendered, but is classified
ILLUSTRATIVE_REPLAY and the mismatch is reported. No scientific code is ever
adjusted to force a match.

Nothing here re-scores an experiment, writes to frozen evidence, or quotes a
replay-derived objective as a result.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import evaluation.stage15_final_test as s15  # noqa: F401  (pins thread env vars)
from paper_figures import sidecar, style
from paper_figures.offline import forbid_network
from paper_figures.selection import (FIGURE_B_ARM, FIGURE_B_ARM_PUBLIC_NAME,
                                     FIGURE_B_RULE, FIGURE_C_RULE, OUTPUT_DIR,
                                     PROJECT_ROOT, RENDER, figure_b_candidates)

DISPLAY = {"beijing": "Beijing", "chengdu": "Chengdu"}

#: Tolerances for the replay-integrity check. Structural fields must match
#: exactly; continuous quantities get a relative tolerance that is tight enough
#: to catch a different trajectory and loose enough to survive floating-point
#: reassociation between a pooled worker run and a single-process replay.
EXACT_FIELDS = ("assigned", "attempted", "delivered", "failed", "unassigned")
CLOSE_FIELDS = ("workload_imbalance", "average_delivery_time_s",
                "total_energy_wh", "energy_per_assigned_task_wh",
                "task_completion_rate_assigned", "makespan_s")
RELATIVE_TOLERANCE = 1e-6


def _frozen_record(ordinal: int) -> dict[str, Any] | None:
    path = s15.RESULT_DIR / "final_records.jsonl"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row.get("ordinal", -1)) == int(ordinal):
            return row
    return None


def replay(ordinal: int, city: str, subarea: int, arm: str) -> dict[str, Any]:
    """One arm, one registered scenario, keeping the episode geometry."""
    from evaluation.metrics import episode_metrics
    from evaluation.stage11c1r_system import _allocation_from_matrix
    from evaluation.stage14_real_city_allocator import (_build_city,
                                                        _leg_outcomes,
                                                        _provenance, _scenario)
    from execution import Simulator
    from uav import EnergyModel

    cached = _build_city(city, subarea)
    run, result, fleet, tasks, spec, small = _scenario(
        ordinal, city, subarea, 0, cached=cached)

    matrix, order, alloc_ms = s15._network_allocation(arm, run, result, fleet,
                                                      tasks)
    allocation = _allocation_from_matrix(matrix, order, fleet, tasks, arm)

    simulator = Simulator.from_config(run, result.scenario,
                                      EnergyModel.from_config(run))
    assert simulator.manager.planner.resource_dominance
    assert simulator.manager.planner.use_a1_anchor
    assert simulator.manager.planner.full_leg_battery
    legs: list[dict[str, Any]] = []
    simulator.manager.planner.leg_diagnostics = legs

    started = time.perf_counter()
    episode = simulator.run(fleet, tasks, allocation)
    total_ms = (time.perf_counter() - started) * 1000.0
    metrics = episode_metrics(episode.missions, fleet,
                              {int(t.task_id): t for t in tasks})

    assigned = int(allocation.assigned_count)
    delivered = int(metrics.get("tasks_delivered", 0) or 0)
    attempted = len(episode.missions)
    energy = float(metrics.get("total_energy_wh", 0.0) or 0.0)
    summary = {k: (float(v) if isinstance(v, (int, float)) else v)
               for k, v in metrics.items()}
    summary.update({
        "assigned": assigned, "attempted": attempted, "delivered": delivered,
        "failed": attempted - delivered,
        "unassigned": int(len(allocation.unassigned)),
        "task_completion_rate_assigned": (delivered / assigned
                                          if assigned else 0.0),
        "attempt_success_rate": delivered / attempted if attempted else 0.0,
        "energy_per_assigned_task_wh": energy / assigned if assigned else 0.0,
        "allocator_runtime_ms": alloc_ms,
        "total_runtime_ms": total_ms,
        "planner_outcomes": _leg_outcomes(legs),
    })
    return {
        "ordinal": ordinal, "city": city, "subarea": subarea, "arm": arm,
        "scenario": result.scenario, "result": result, "episode": episode,
        "fleet": fleet, "tasks": tasks, "allocation": allocation,
        "summary": summary,
        "provenance": _provenance(result, spec, small, city, subarea),
        "seed": ordinal,
    }


def check_integrity(replayed: dict[str, Any]) -> dict[str, Any]:
    """Compare a replay against the frozen record for the same ordinal/arm."""
    frozen = _frozen_record(replayed["ordinal"])
    report: dict[str, Any] = {
        "frozen_record_found": frozen is not None,
        "frozen_record_file": (s15.RESULT_DIR / "final_records.jsonl")
        .relative_to(PROJECT_ROOT).as_posix(),
        "arm": replayed["arm"],
        "structural": {}, "summary": {}, "mismatches": [],
    }
    if frozen is None:
        # No record to compare against is NOT a pass. Downgrade explicitly
        # here: an early return that leaves the verdict unset would let a
        # figure be written with no classification at all.
        report["mismatches"].append("no frozen record for this ordinal")
        report["reproduces_frozen_summary"] = False
        report["classification"] = sidecar.ILLUSTRATIVE_REPLAY
        return report

    # ---- structural identity: scenario, not outcome ----------------------- #
    for key, mine in (("ordinal", replayed["ordinal"]),
                      ("city", replayed["city"]),
                      ("subarea", replayed["subarea"]),
                      ("n_uav", int(replayed["fleet"].fleet_size)),
                      ("n_task", int(len(replayed["tasks"])))):
        theirs = frozen.get(key)
        ok = theirs == mine
        report["structural"][key] = {"replay": mine, "frozen": theirs,
                                     "match": ok}
        if not ok:
            report["mismatches"].append(f"{key}: replay={mine} frozen={theirs}")

    prov_frozen = frozen.get("provenance") or {}
    prov_mine = replayed["provenance"]
    for key in ("center_lat", "center_lon", "crs", "map_shape", "voxel_size_m",
                "min_agl", "max_altitude"):
        theirs, mine = prov_frozen.get(key), prov_mine.get(key)
        ok = theirs == mine
        report["structural"]["provenance." + key] = {
            "replay": mine, "frozen": theirs, "match": ok}
        if not ok:
            report["mismatches"].append(
                f"provenance.{key}: replay={mine} frozen={theirs}")

    # ---- the arm's own summary quantities --------------------------------- #
    arm_frozen = (frozen.get("arms") or {}).get(replayed["arm"]) or {}
    mine_summary = replayed["summary"]
    for key in EXACT_FIELDS:
        theirs, mine = arm_frozen.get(key), mine_summary.get(key)
        ok = theirs is not None and int(theirs) == int(mine)
        report["summary"][key] = {"replay": mine, "frozen": theirs,
                                  "match": ok, "rule": "exact"}
        if not ok:
            report["mismatches"].append(
                f"{key}: replay={mine} frozen={theirs}")
    for key in CLOSE_FIELDS:
        theirs, mine = arm_frozen.get(key), mine_summary.get(key)
        if theirs is None or mine is None:
            report["summary"][key] = {"replay": mine, "frozen": theirs,
                                      "match": None, "rule": "unavailable"}
            continue
        scale = max(abs(float(theirs)), 1e-9)
        delta = abs(float(mine) - float(theirs))
        ok = delta / scale <= RELATIVE_TOLERANCE
        report["summary"][key] = {"replay": float(mine), "frozen": float(theirs),
                                  "abs_delta": delta,
                                  "relative_delta": delta / scale,
                                  "match": ok,
                                  "rule": f"relative <= {RELATIVE_TOLERANCE:g}"}
        if not ok:
            report["mismatches"].append(
                f"{key}: replay={mine!r} frozen={theirs!r} "
                f"(relative {delta / scale:.3e})")

    report["reproduces_frozen_summary"] = not report["mismatches"]
    report["classification"] = (sidecar.FROZEN_SCENARIO_REPLAY
                                if report["reproduces_frozen_summary"]
                                else sidecar.ILLUSTRATIVE_REPLAY)
    return report


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def _terrain_backdrop(ax: Any, scenario: Any) -> None:
    from matplotlib.colors import LightSource

    spec = scenario.spec
    terrain = scenario.terrain.height
    heights = np.asarray(scenario.building_heights, dtype=np.float64)
    x0, y0 = spec.origin[0], spec.origin[1]
    extent = (x0, x0 + spec.size_x, y0, y0 + spec.size_y)

    relief = float(terrain.max() - terrain.min())
    exaggeration = 1.0 if relief > 40.0 else max(1.0, 40.0 / max(relief, 1e-6))
    shade = LightSource(azdeg=315.0, altdeg=45.0).hillshade(
        terrain * exaggeration, dx=spec.voxel_size, dy=spec.voxel_size)
    ax.imshow(shade.T, extent=extent, origin="lower", cmap="Greys_r",
              vmin=0.0, vmax=1.0, alpha=0.75, zorder=1,
              interpolation="bilinear")
    # Neutral grey, never a hue: every colour in these panels belongs to a UAV.
    masked = np.ma.masked_where(heights <= 0.0, heights)
    ax.imshow(masked.T, extent=extent, origin="lower", cmap="Greys",
              vmin=0.0, vmax=float(max(heights.max(), 1.0)) * 1.4,
              alpha=0.55, zorder=2, interpolation="nearest")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")


def _uav_style(index: int) -> dict[str, Any]:
    return {"colour": style.UAV_COLOURS[index % len(style.UAV_COLOURS)],
            "linestyle": style.UAV_LINESTYLES[index % len(style.UAV_LINESTYLES)],
            "marker": style.UAV_MARKERS[index % len(style.UAV_MARKERS)]}


def _missions_by_uav(episode: Any) -> dict[int, list[Any]]:
    out: dict[int, list[Any]] = {}
    for mission in episode.missions:
        if mission.assigned_uav < 0:
            continue
        out.setdefault(int(mission.assigned_uav), []).append(mission)
    return out


def _draw_buildings_3d(ax: Any, scenario: Any, limit: int = 140) -> None:
    buildings = sorted(scenario.buildings, key=lambda b: b.height,
                       reverse=True)[:limit]
    if not buildings:
        return
    ax.bar3d([b.x_min for b in buildings], [b.y_min for b in buildings],
             [b.ground_height for b in buildings],
             [b.x_max - b.x_min for b in buildings],
             [b.y_max - b.y_min for b in buildings],
             [b.height for b in buildings],
             color="0.62", alpha=0.30, shade=True, zsort="max", zorder=1)


def render_figure_b(replayed: dict[str, Any], integrity: dict[str, Any],
                    out: Path) -> dict[str, Any]:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    scenario = replayed["scenario"]
    episode = replayed["episode"]
    spec = scenario.spec
    terrain = scenario.terrain.height
    by_uav = _missions_by_uav(episode)
    order = sorted(by_uav)

    figure = plt.figure(figsize=(7.2, 3.5))
    ax3d = figure.add_subplot(1, 2, 1, projection="3d")
    ax2d = figure.add_subplot(1, 2, 2)

    # ------------------------------------------------------------- 3D view --
    stride = max(1, spec.nx // 34)
    xs = spec.origin[0] + (np.arange(0, spec.nx, stride) + 0.5) * spec.voxel_size
    ys = spec.origin[1] + (np.arange(0, spec.ny, stride) + 0.5) * spec.voxel_size
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    ax3d.plot_surface(gx, gy, terrain[::stride, ::stride], color="0.80",
                      alpha=0.65, linewidth=0, antialiased=False, zorder=0,
                      shade=True)
    _draw_buildings_3d(ax3d, scenario)

    depots: set[tuple[float, float, float]] = set()
    top = float(terrain.min())
    for index, uav in enumerate(order):
        look = _uav_style(index)
        for mission in by_uav[uav]:
            for path, width in ((mission.delivery_path, 1.25),
                                (mission.return_path, 0.85)):
                if not path:
                    continue
                pts = np.asarray(path, dtype=np.float64)
                ax3d.plot(pts[:, 0], pts[:, 1], pts[:, 2],
                          color=look["colour"], linestyle=look["linestyle"],
                          linewidth=width, alpha=0.95, zorder=4)
                top = max(top, float(pts[:, 2].max()))
            if mission.delivery_path:
                depots.add(tuple(mission.delivery_path[0]))
                end = np.asarray(mission.delivery_path[-1], dtype=np.float64)
                ax3d.scatter([end[0]], [end[1]], [end[2]],
                             marker=look["marker"], s=13,
                             facecolor=look["colour"] if mission.is_completed
                             else "none",
                             edgecolor=look["colour"], linewidths=0.7,
                             depthshade=False, zorder=5)
    if depots:
        dep = np.asarray(sorted(depots), dtype=np.float64)
        ax3d.scatter(dep[:, 0], dep[:, 1], dep[:, 2], marker="s", s=26,
                     facecolor="black", edgecolor="white", linewidths=0.5,
                     depthshade=False, zorder=6)

    ax3d.set_xlim(spec.origin[0], spec.origin[0] + spec.size_x)
    ax3d.set_ylim(spec.origin[1], spec.origin[1] + spec.size_y)
    ax3d.set_zlim(float(terrain.min()), max(top * 1.02, float(terrain.max()) + 20.0))
    ax3d.set_xticks([]); ax3d.set_yticks([])
    ax3d.tick_params(axis="z", labelsize=style.BASE_PT - 2.0, pad=-1.0)
    ax3d.set_zlabel("altitude [m]", fontsize=style.BASE_PT - 1.0, labelpad=-6)
    ax3d.view_init(elev=RENDER["figure_b"]["view_elev_deg"],
                   azim=RENDER["figure_b"]["view_azim_deg"])
    try:
        ax3d.set_box_aspect((1.0, 1.0, 0.48))
    except Exception:                              # pragma: no cover
        pass
    for pane in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        pane.pane.set_alpha(0.0)
    ax3d.grid(False)
    style.panel_label(ax3d, "(a)", three_d=True, x=0.0, y=1.0)

    # --------------------------------------------------------- top-down view --
    _terrain_backdrop(ax2d, scenario)
    for index, uav in enumerate(order):
        look = _uav_style(index)
        for mission in by_uav[uav]:
            for path, width, alpha in ((mission.delivery_path, 1.15, 0.95),
                                       (mission.return_path, 0.8, 0.7)):
                if not path:
                    continue
                pts = np.asarray(path, dtype=np.float64)
                ax2d.plot(pts[:, 0], pts[:, 1], color=look["colour"],
                          linestyle=look["linestyle"], linewidth=width,
                          alpha=alpha, zorder=4)
            if mission.delivery_path:
                end = np.asarray(mission.delivery_path[-1], dtype=np.float64)
                ax2d.scatter([end[0]], [end[1]], marker=look["marker"], s=16,
                             facecolor=look["colour"] if mission.is_completed
                             else "none",
                             edgecolor=look["colour"], linewidths=0.7, zorder=5)
    if depots:
        dep = np.asarray(sorted(depots), dtype=np.float64)
        ax2d.scatter(dep[:, 0], dep[:, 1], marker="s", s=30,
                     facecolor="black", edgecolor="white", linewidths=0.6,
                     zorder=6)
    ax2d.set_xticks([]); ax2d.set_yticks([])
    style.panel_label(ax2d, "(b)")
    style.scale_bar(ax2d, 200.0, x0=spec.origin[0] + 0.06 * spec.size_x,
                    y0=spec.origin[1] + 0.055 * spec.size_y)
    style.north_arrow(ax2d, spec.origin[0] + 0.94 * spec.size_x,
                      spec.origin[1] + 0.055 * spec.size_y,
                      0.10 * spec.size_y)

    handles = [Line2D([], [], color=_uav_style(i)["colour"],
                      linestyle=_uav_style(i)["linestyle"],
                      marker=_uav_style(i)["marker"], markersize=3.2,
                      linewidth=1.1, label=f"UAV {u + 1}")
               for i, u in enumerate(order)]
    handles += [
        Line2D([], [], color="black", marker="s", linestyle="none",
               markersize=4.2, markeredgecolor="white", label="depot"),
        Line2D([], [], color="0.35", marker="o", linestyle="none",
               markersize=3.6, markerfacecolor="0.35", label="delivered"),
        Line2D([], [], color="0.35", marker="o", linestyle="none",
               markersize=3.6, markerfacecolor="none", label="not delivered"),
        Line2D([], [], color="0.35", linestyle="-", linewidth=1.2,
               label="outbound"),
        Line2D([], [], color="0.35", linestyle="-", linewidth=0.7, alpha=0.7,
               label="return"),
    ]
    # Anchored INSIDE the figure: a negative anchor is dropped by the tight
    # bounding box on save and the legend silently disappears.
    figure.legend(handles=handles, loc="lower center",
                  ncol=min(len(handles), 6), frameon=False,
                  fontsize=style.BASE_PT - 1.6,
                  bbox_to_anchor=(0.5, 0.005), handlelength=2.2,
                  columnspacing=1.1, handletextpad=0.5)

    figure.subplots_adjust(left=0.0, right=0.995, top=0.99, bottom=0.17,
                           wspace=0.02)
    stem = out / "figure_B_multi_uav_real_city_mission"
    files = style.save_all(figure, stem)
    return {"stem": stem, "files": files, "n_uav": len(order),
            "n_missions": len(episode.missions)}


def render_figure_c(replayed: dict[str, Any], out: Path) -> dict[str, Any] | None:
    """One certified delivery leg: 3D, top-down, altitude against terrain."""
    import matplotlib.pyplot as plt

    scenario = replayed["scenario"]
    spec = scenario.spec
    terrain = scenario.terrain.height

    candidates = [m for m in replayed["episode"].missions
                  if m.is_completed and m.delivery_path]
    if not candidates:
        return None
    mission = sorted(candidates, key=lambda m: int(m.task_id))[0]
    pts = np.asarray(mission.delivery_path, dtype=np.float64)

    figure = plt.figure(figsize=(7.2, 2.5))
    ax3d = figure.add_subplot(1, 3, 1, projection="3d")
    ax_top = figure.add_subplot(1, 3, 2)
    ax_alt = figure.add_subplot(1, 3, 3)

    # Panel (a) zooms to the leg's own neighbourhood: at full 600 m extent the
    # route occupies one corner and is unreadable. Panel (b) keeps the whole
    # map, so the context is not lost.
    pad = 90.0
    zx0 = max(spec.origin[0], float(pts[:, 0].min()) - pad)
    zx1 = min(spec.origin[0] + spec.size_x, float(pts[:, 0].max()) + pad)
    zy0 = max(spec.origin[1], float(pts[:, 1].min()) - pad)
    zy1 = min(spec.origin[1] + spec.size_y, float(pts[:, 1].max()) + pad)

    # Subset the surface to the zoom box: matplotlib's 3D axes do not clip a
    # plot_surface to xlim/ylim, so a full-extent plane spills past the frame.
    ix0 = max(0, int((zx0 - spec.origin[0]) / spec.voxel_size))
    ix1 = min(spec.nx, int(np.ceil((zx1 - spec.origin[0]) / spec.voxel_size)) + 1)
    iy0 = max(0, int((zy0 - spec.origin[1]) / spec.voxel_size))
    iy1 = min(spec.ny, int(np.ceil((zy1 - spec.origin[1]) / spec.voxel_size)) + 1)
    xs = spec.origin[0] + (np.arange(ix0, ix1) + 0.5) * spec.voxel_size
    ys = spec.origin[1] + (np.arange(iy0, iy1) + 0.5) * spec.voxel_size
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    ax3d.plot_surface(gx, gy, terrain[ix0:ix1, iy0:iy1], color="0.80",
                      alpha=0.6, linewidth=0, antialiased=False, shade=True)
    near = [b for b in scenario.buildings
            if b.x_max >= zx0 and b.x_min <= zx1
            and b.y_max >= zy0 and b.y_min <= zy1]
    if near:
        ax3d.bar3d([b.x_min for b in near], [b.y_min for b in near],
                   [b.ground_height for b in near],
                   [b.x_max - b.x_min for b in near],
                   [b.y_max - b.y_min for b in near],
                   [b.height for b in near],
                   color="0.62", alpha=0.32, shade=True, zsort="max", zorder=1)
    ax3d.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#1b6ca8", linewidth=1.6,
              zorder=5)
    ax3d.scatter([pts[0, 0]], [pts[0, 1]], [pts[0, 2]], marker="s", s=24,
                 facecolor="black", edgecolor="white", linewidths=0.5,
                 depthshade=False, zorder=6)
    ax3d.scatter([pts[-1, 0]], [pts[-1, 1]], [pts[-1, 2]], marker="o", s=22,
                 facecolor="#c1462f", edgecolor="white", linewidths=0.5,
                 depthshade=False, zorder=6)
    # Square the zoom box so the ground plane is not stretched.
    half = max(zx1 - zx0, zy1 - zy0) / 2.0
    cx, cy = (zx0 + zx1) / 2.0, (zy0 + zy1) / 2.0
    ax3d.set_xlim(cx - half, cx + half)
    ax3d.set_ylim(cy - half, cy + half)
    ax3d.set_zlim(float(terrain.min()), float(pts[:, 2].max()) * 1.04)
    ax3d.set_xticks([]); ax3d.set_yticks([])
    ax3d.tick_params(axis="z", labelsize=style.BASE_PT - 2.2, pad=-1.0)
    ax3d.set_zlabel("altitude [m]", fontsize=style.BASE_PT - 1.2, labelpad=-6)
    ax3d.view_init(elev=RENDER["figure_c"]["view_elev_deg"],
                   azim=RENDER["figure_c"]["view_azim_deg"])
    try:
        ax3d.set_box_aspect((1.0, 1.0, 0.50))
    except Exception:                              # pragma: no cover
        pass
    for pane in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        pane.pane.set_alpha(0.0)
    ax3d.grid(False)
    style.panel_label(ax3d, "(a)", three_d=True, x=0.0, y=1.0)

    _terrain_backdrop(ax_top, scenario)
    ax_top.plot(pts[:, 0], pts[:, 1], color="#1b6ca8", linewidth=1.4, zorder=4)
    ax_top.scatter([pts[0, 0]], [pts[0, 1]], marker="s", s=28,
                   facecolor="black", edgecolor="white", linewidths=0.6,
                   zorder=5, label="depot")
    ax_top.scatter([pts[-1, 0]], [pts[-1, 1]], marker="o", s=24,
                   facecolor="#c1462f", edgecolor="white", linewidths=0.6,
                   zorder=5, label="delivery point")
    ax_top.set_xticks([]); ax_top.set_yticks([])
    ax_top.legend(loc="upper right", fontsize=style.BASE_PT - 2.0,
                  framealpha=0.85, borderpad=0.3, handletextpad=0.3)
    style.panel_label(ax_top, "(b)")
    style.scale_bar(ax_top, 200.0, x0=spec.origin[0] + 0.06 * spec.size_x,
                    y0=spec.origin[1] + 0.055 * spec.size_y)
    style.north_arrow(ax_top, spec.origin[0] + 0.93 * spec.size_x,
                      spec.origin[1] + 0.30 * spec.size_y,
                      0.10 * spec.size_y)

    steps = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    ix = np.clip(((pts[:, 0] - spec.origin[0]) / spec.voxel_size).astype(int),
                 0, spec.nx - 1)
    iy = np.clip(((pts[:, 1] - spec.origin[1]) / spec.voxel_size).astype(int),
                 0, spec.ny - 1)
    ground = terrain[ix, iy]
    ax_alt.fill_between(along, float(terrain.min()) - 5.0, ground,
                        color="0.82", linewidth=0.0, zorder=1, label="terrain")
    ax_alt.plot(along, pts[:, 2], color="#1b6ca8", linewidth=1.4, zorder=3,
                label="flown altitude")
    ax_alt.plot(along, ground + replayed["provenance"]["min_agl"],
                color="#8a1c1c", linestyle="--", linewidth=0.8, zorder=2,
                label="minimum AGL")
    ax_alt.set_xlabel("distance along route [m]")
    ax_alt.set_ylabel("altitude [m]")
    ax_alt.set_xlim(0.0, float(along[-1]) if along[-1] > 0 else 1.0)
    ax_alt.margins(y=0.10)
    ax_alt.grid(alpha=0.25, linewidth=0.35)
    ax_alt.legend(loc="best", fontsize=style.BASE_PT - 2.0, framealpha=0.85,
                  borderpad=0.3, handletextpad=0.4)
    style.panel_label(ax_alt, "(c)")

    figure.subplots_adjust(left=0.005, right=0.985, top=0.96, bottom=0.17,
                           wspace=0.16)
    stem = out / "figure_C_certified_delivery_leg"
    files = style.save_all(figure, stem)
    return {
        "stem": stem, "files": files,
        "leg": {
            "task_id": int(mission.task_id),
            "uav": int(mission.assigned_uav) + 1,
            "waypoints": int(len(pts)),
            "planar_distance_m": round(float(along[-1]), 2),
            "altitude_min_m": round(float(pts[:, 2].min()), 2),
            "altitude_max_m": round(float(pts[:, 2].max()), 2),
        },
    }


def render(output_dir: Path | None = None) -> dict[str, Any]:
    forbid_network()
    style.use_style()
    out = Path(output_dir or OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    candidates = figure_b_candidates()
    beijing = candidates[0]
    attempts, chosen, skipped = [], None, []
    for candidate in [beijing["preferred"]] + beijing["fallbacks"]:
        try:
            chosen = replay(candidate["ordinal"], "beijing",
                            candidate["subarea"], FIGURE_B_ARM)
            break
        except Exception as error:                 # pragma: no cover
            skipped.append({"ordinal": candidate["ordinal"],
                            "error": f"{type(error).__name__}: {error}"})
            attempts.append(candidate["ordinal"])
    if chosen is None:                             # pragma: no cover
        raise RuntimeError("no Beijing scenario completed the replay: %s"
                           % skipped)

    integrity = check_integrity(chosen)
    figure_b = render_figure_b(chosen, integrity, out)
    figure_c = render_figure_c(chosen, out)

    prov = chosen["provenance"]
    caches = {
        "osm": (f"data/real_city/beijing/raw/osm/"
                f"s14_beijing_600_{chosen['subarea']}.json"),
        "fabdem_tiles": sorted(
            p.name for p in (PROJECT_ROOT / "data/real_city/beijing/raw/dem"
                             / "fabdem").glob("*.tif")),
        "gba_cells": sorted(
            p.name for p in (PROJECT_ROOT / "data/real_city/beijing/raw/gba")
            .glob("*.json")),
    }
    allocator = {
        "public_name": FIGURE_B_ARM_PUBLIC_NAME,
        "internal_arm": FIGURE_B_ARM,
        "checkpoint": s15.ARMS[FIGURE_B_ARM]["checkpoint"],
        "checkpoint_sha256": s15.checkpoint_hashes().get(FIGURE_B_ARM),
        "tokens": s15.ARMS[FIGURE_B_ARM]["tokens"],
        "geometry_head": bool(s15.ARMS[FIGURE_B_ARM]["geometry"]),
        "normalisation_sha256": s15.NORMALISATION_SHA,
        "inference_device": "cpu",
        "decoder": "load_aware_greedy / standardized / alpha 0.1 / "
                   "task_count / margin_desc",
    }
    planner = {
        "identity": "certified finite-battery resource-aware planner",
        "resource_dominance": True, "use_a1_anchor": True,
        "full_leg_battery": True,
        "max_expansions": 400000,
        "note": "identical on every Stage 15 arm; unchanged by this figure",
    }
    scenarios = [{
        "city": chosen["city"], "subarea": chosen["subarea"],
        "registered_ordinal": chosen["ordinal"], "seed": chosen["seed"],
        "n_uav": int(chosen["fleet"].fleet_size),
        "n_task": int(len(chosen["tasks"])),
        "crs": prov.get("crs"), "center_lat": prov.get("center_lat"),
        "center_lon": prov.get("center_lon"),
        "extent_m": prov.get("extent_m"),
        "skipped_ordinals": skipped,
    }]

    notes = [
        "No frozen record in this project stores path geometry, so a route "
        "figure cannot be drawn from a record; it must be replayed.",
        "The replay is legitimate because the core scientific source at HEAD "
        "is unchanged from the final-experiment commit, the scenario is "
        "deterministic in its registered ordinal, and allocator inference runs "
        "on CPU.",
        "Internal arm names are not shown in the artwork. The figure is "
        "labelled only as: " + FIGURE_B_ARM_PUBLIC_NAME + ".",
        "No objective value from this replay is quoted as a result.",
    ]
    if not integrity["reproduces_frozen_summary"]:
        notes.append("REPLAY DID NOT REPRODUCE THE FROZEN SUMMARY; this figure "
                     "is ILLUSTRATIVE_REPLAY and its numbers are not the "
                     "frozen result.")

    written = []
    sc_b = sidecar.write(
        figure_b["stem"],
        purpose="Multi-UAV real-city mission: assigned tasks, depots and flown "
                "routes for one registered sealed-city scenario.",
        classification=integrity["classification"], files=figure_b["files"],
        cities=[chosen["city"]], scenarios=scenarios, source_caches=caches,
        allocator=allocator, planner=planner, path_geometry_replayed=True,
        summary_consistency=integrity, selection_rule=FIGURE_B_RULE,
        render_parameters=RENDER["figure_b"], notes=notes)
    written.append({"stem": figure_b["stem"].name, "files": figure_b["files"],
                    "sidecar": sc_b.name})

    if figure_c is not None:
        sc_c = sidecar.write(
            figure_c["stem"],
            purpose="One certified delivery leg from the same replayed "
                    "episode: 3D route, ground track and altitude against "
                    "terrain.",
            classification=integrity["classification"],
            files=figure_c["files"], cities=[chosen["city"]],
            scenarios=[dict(scenarios[0], leg=figure_c["leg"])],
            source_caches=caches, allocator=allocator, planner=planner,
            path_geometry_replayed=True, summary_consistency=integrity,
            selection_rule=FIGURE_C_RULE,
            render_parameters=RENDER["figure_c"], notes=notes)
        written.append({"stem": figure_c["stem"].name,
                        "files": figure_c["files"], "sidecar": sc_c.name})

    return {
        "figures": written,
        "scenario": scenarios[0],
        "arm": allocator,
        "integrity": integrity,
        "figure_b": {k: v for k, v in figure_b.items() if k != "stem"},
        "figure_c": ({k: v for k, v in figure_c.items() if k != "stem"}
                     if figure_c else None),
    }


if __name__ == "__main__":  # pragma: no cover - operator entry point
    print(json.dumps(render(), indent=1, default=str))
