"""
evaluation/visualization.py
---------------------------
Figures for the MT-BP-LHA* project.

Stage      : 1  (city rendering, IMPLEMENTED)
             12 (trajectories, Gantt, baseline comparisons -- NOT IMPLEMENTED)

`plot_city(scenario)` produces the Stage-1 sanity figure: a 3D view of the
generated city plus the three flat views that reveal generation bugs a 3D render
hides (building heights, a horizontal risk slice, and the vertical wind /
occupancy profiles).

Matplotlib is forced onto the non-interactive Agg backend on import, because this
module runs head-less on servers and inside tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must follow the backend choice)
import numpy as np
from matplotlib.figure import Figure  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

if TYPE_CHECKING:
    from environment.city_generator import CityScenario

__all__ = [
    "plot_city",
    "plot_episode",
    "plot_path",
    "save_city_figure",
    "save_episode_figure",
    "save_path_figure",
]

FloatArray = NDArray[np.float32]

_MAX_BUILDING_BARS = 400  # 3D bars are slow; render the tallest ones only


def _plot_city_3d(ax: Any, scenario: "CityScenario", cfg: Mapping[str, Any]) -> None:
    """Terrain surface + building boxes + optional wind quiver."""
    spec = scenario.spec
    terrain = scenario.terrain

    stride = max(1, spec.nx // 40)
    xs = spec.origin[0] + (np.arange(0, spec.nx, stride) + 0.5) * spec.voxel_size
    ys = spec.origin[1] + (np.arange(0, spec.ny, stride) + 0.5) * spec.voxel_size
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    ax.plot_surface(
        grid_x,
        grid_y,
        terrain.height[::stride, ::stride],
        cmap="terrain",
        alpha=0.85,
        linewidth=0,
        antialiased=False,
        zorder=1,
    )

    total_buildings = len(scenario.buildings)
    buildings = sorted(scenario.buildings, key=lambda b: b.height, reverse=True)
    truncated = total_buildings > _MAX_BUILDING_BARS
    buildings = buildings[:_MAX_BUILDING_BARS]
    if buildings:
        alpha = float(cfg.get("building_alpha", 0.35))
        heights = np.array([b.height for b in buildings], dtype=np.float32)
        norm = plt.Normalize(vmin=float(heights.min()), vmax=float(heights.max()))
        colors = plt.get_cmap("plasma")(norm(heights))
        ax.bar3d(
            [b.x_min for b in buildings],
            [b.y_min for b in buildings],
            [b.ground_height for b in buildings],
            [b.x_max - b.x_min for b in buildings],
            [b.y_max - b.y_min for b in buildings],
            list(heights),
            color=colors,
            alpha=alpha,
            shade=True,
            zsort="max",
        )

    if bool(cfg.get("show_wind_quiver", True)):
        # Cap the arrow count so a 200-wide grid does not turn into a blue mesh.
        step = max(int(cfg.get("wind_quiver_stride", 8)), spec.nx // 16, spec.ny // 16, 1)
        layer = min(spec.nz - 1, int(0.7 * spec.nz))
        qx = spec.origin[0] + (np.arange(0, spec.nx, step) + 0.5) * spec.voxel_size
        qy = spec.origin[1] + (np.arange(0, spec.ny, step) + 0.5) * spec.voxel_size
        mesh_x, mesh_y = np.meshgrid(qx, qy, indexing="ij")
        altitude = float(scenario.voxel_map.altitude_grid()[layer])
        wind = scenario.voxel_map.wind[::step, ::step, layer, :]
        # Longest arrow spans 80 % of the sample spacing, so arrows never overlap.
        spacing = step * spec.voxel_size
        scale = 0.8 * spacing / max(1e-3, float(np.linalg.norm(wind, axis=-1).max()))
        ax.quiver(
            mesh_x,
            mesh_y,
            np.full_like(mesh_x, altitude),
            wind[..., 0] * scale,
            wind[..., 1] * scale,
            wind[..., 2] * scale,
            color="tab:blue",
            linewidth=0.6,
            arrow_length_ratio=0.35,
        )

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("altitude [m]")
    ax.set_zlim(terrain.min_height, spec.origin[2] + spec.size_z)
    shown = f" (tallest {_MAX_BUILDING_BARS} drawn)" if truncated else ""
    ax.set_title(
        f"3D city  |  {total_buildings} buildings{shown}  |  "
        f"occupied {scenario.voxel_map.occupancy_ratio:.1%}"
    )
    ax.view_init(elev=32.0, azim=-58.0)


def _plot_building_heights(ax: Any, scenario: "CityScenario") -> None:
    spec = scenario.spec
    extent = (
        spec.origin[1],
        spec.origin[1] + spec.size_y,
        spec.origin[0],
        spec.origin[0] + spec.size_x,
    )
    image = ax.imshow(
        scenario.building_heights,
        origin="lower",
        extent=extent,
        cmap="magma",
        aspect="equal",
    )
    plt.colorbar(image, ax=ax, shrink=0.82, label="building height [m]")
    ax.set_title("Building height map (density + height zoning)")
    ax.set_xlabel("y [m]")
    ax.set_ylabel("x [m]")


def _plot_risk_slice(ax: Any, scenario: "CityScenario") -> None:
    voxel_map = scenario.voxel_map
    spec = scenario.spec
    min_agl = float(scenario.config_summary.get("min_agl", 30.0))
    altitudes = voxel_map.altitude_grid()
    target = scenario.terrain.min_height + min_agl
    layer = int(np.argmin(np.abs(altitudes - target)))
    extent = (
        spec.origin[1],
        spec.origin[1] + spec.size_y,
        spec.origin[0],
        spec.origin[0] + spec.size_x,
    )
    image = ax.imshow(
        voxel_map.risk[:, :, layer],
        origin="lower",
        extent=extent,
        cmap="inferno",
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
    )
    plt.colorbar(image, ax=ax, shrink=0.82, label="risk [0, 1]")
    occupied = voxel_map.occupied[:, :, layer]
    ax.contour(
        np.linspace(extent[0], extent[1], spec.ny),
        np.linspace(extent[2], extent[3], spec.nx),
        occupied.astype(np.float32),
        levels=[0.5],
        colors="cyan",
        linewidths=0.5,
    )
    ax.set_title(f"Risk slice at {altitudes[layer]:.0f} m (cyan = occupied)")
    ax.set_xlabel("y [m]")
    ax.set_ylabel("x [m]")


def _plot_vertical_profiles(ax: Any, scenario: "CityScenario") -> None:
    voxel_map = scenario.voxel_map
    altitudes = voxel_map.altitude_grid()
    occupancy = voxel_map.occupied.mean(axis=(0, 1)) * 100.0
    speed = voxel_map.wind_speed().mean(axis=(0, 1))

    ax.plot(occupancy, altitudes, color="tab:red", label="occupied [%]")
    ax.set_xlabel("occupied volume per layer [%]", color="tab:red")
    ax.tick_params(axis="x", colors="tab:red")
    ax.set_ylabel("altitude [m]")

    twin = ax.twiny()
    twin.plot(speed, altitudes, color="tab:blue", label="mean wind [m/s]")
    twin.set_xlabel("mean wind speed [m/s]", color="tab:blue")
    twin.tick_params(axis="x", colors="tab:blue")

    min_agl = float(scenario.config_summary.get("min_agl", 0.0))
    max_altitude = float(scenario.config_summary.get("max_altitude", altitudes[-1]))
    ax.axhline(scenario.terrain.max_height + min_agl, color="gray", ls="--", lw=0.8)
    ax.axhline(max_altitude, color="black", ls="--", lw=0.8)
    ax.set_title("Vertical profiles (dashed = min AGL / ceiling)")
    ax.grid(alpha=0.25)


def plot_city(scenario: "CityScenario", render_cfg: Mapping[str, Any] | None = None) -> Figure:
    """Build the Stage-1 four-panel city figure and return it (nothing is saved)."""
    cfg = dict(render_cfg or {})
    figure = plt.figure(figsize=(15.0, 11.0), constrained_layout=True)
    grid = figure.add_gridspec(2, 2)

    _plot_city_3d(figure.add_subplot(grid[0, 0], projection="3d"), scenario, cfg)
    _plot_building_heights(figure.add_subplot(grid[0, 1]), scenario)
    _plot_risk_slice(figure.add_subplot(grid[1, 0]), scenario)
    _plot_vertical_profiles(figure.add_subplot(grid[1, 1]), scenario)

    figure.suptitle(
        f"MT-BP-LHA*  Stage 1  |  seed={scenario.seed}  |  "
        f"{scenario.spec.nx}x{scenario.spec.ny}x{scenario.spec.nz} voxels "
        f"@ {scenario.spec.voxel_size:g} m",
        fontsize=14,
    )
    return figure


def save_city_figure(
    scenario: "CityScenario",
    path: str | Path,
    dpi: int = 200,
    render_cfg: Mapping[str, Any] | None = None,
) -> Path:
    """Render `plot_city` to disk and close the figure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure = plot_city(scenario, render_cfg)
    try:
        figure.savefig(target, dpi=int(dpi), bbox_inches="tight")
    finally:
        plt.close(figure)
    return target


# --------------------------------------------------------------------------- #
# Stage 4 -- planned path
# --------------------------------------------------------------------------- #
def _draw_buildings_2d(ax: Any, scenario: "CityScenario") -> None:
    from matplotlib.patches import Rectangle

    heights = [b.height for b in scenario.buildings] or [1.0]
    norm = plt.Normalize(vmin=min(heights), vmax=max(heights))
    cmap = plt.get_cmap("Greys")
    for building in scenario.buildings:
        ax.add_patch(
            Rectangle(
                (building.y_min, building.x_min),
                building.y_max - building.y_min,
                building.x_max - building.x_min,
                facecolor=cmap(0.35 + 0.5 * norm(building.height)),
                edgecolor="none",
                zorder=1,
            )
        )


def _plot_path_3d(ax: Any, scenario: "CityScenario", plan: Any,
                  cfg: Mapping[str, Any]) -> None:
    spec = scenario.spec
    stride = max(1, spec.nx // 40)
    xs = spec.origin[0] + (np.arange(0, spec.nx, stride) + 0.5) * spec.voxel_size
    ys = spec.origin[1] + (np.arange(0, spec.ny, stride) + 0.5) * spec.voxel_size
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    ax.plot_surface(
        grid_x, grid_y, scenario.terrain.height[::stride, ::stride],
        cmap="terrain", alpha=0.55, linewidth=0, antialiased=False, zorder=1,
    )

    outbound = np.asarray(plan.outbound, dtype=np.float64) if plan.outbound else None
    inbound = np.asarray(plan.inbound, dtype=np.float64) if plan.inbound else None

    # Only draw buildings near the corridor, otherwise the path disappears.
    if outbound is not None and len(outbound):
        corridor = outbound if inbound is None else np.vstack([outbound, inbound])
        margin = 6.0 * spec.voxel_size
        near = [
            b for b in scenario.buildings
            if np.min(np.hypot(corridor[:, 0] - 0.5 * (b.x_min + b.x_max),
                               corridor[:, 1] - 0.5 * (b.y_min + b.y_max))) < margin + 60.0
        ]
        alpha = float(cfg.get("building_alpha", 0.35))
        if near:
            ax.bar3d(
                [b.x_min for b in near], [b.y_min for b in near],
                [b.ground_height for b in near],
                [b.x_max - b.x_min for b in near], [b.y_max - b.y_min for b in near],
                [b.height for b in near],
                color="0.55", alpha=alpha, shade=True, zsort="max",
            )

    if outbound is not None:
        ax.plot(outbound[:, 0], outbound[:, 1], outbound[:, 2],
                color="tab:red", lw=2.4, label="outbound (loaded)", zorder=5)
    if inbound is not None:
        ax.plot(inbound[:, 0], inbound[:, 1], inbound[:, 2],
                color="tab:blue", lw=2.0, ls="--", label="return (empty)", zorder=5)
    if outbound is not None and len(outbound):
        ax.scatter(*outbound[0], color="lime", s=90, marker="^",
                   edgecolor="black", label="depot", zorder=6)
        ax.scatter(*outbound[-1], color="gold", s=120, marker="*",
                   edgecolor="black", label="delivery point", zorder=6)

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("altitude [m]")
    ax.set_zlim(scenario.terrain.min_height, spec.origin[2] + spec.size_z)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(
        f"3D path  |  {plan.distance_total_m:.0f} m  |  "
        f"{plan.energy_total_wh:.1f} Wh  |  {plan.duration_total_s / 60:.1f} min"
    )
    ax.view_init(elev=34.0, azim=-58.0)


def _plot_path_topdown(ax: Any, scenario: "CityScenario", plan: Any) -> None:
    spec = scenario.spec
    _draw_buildings_2d(ax, scenario)
    if plan.outbound:
        out = np.asarray(plan.outbound, dtype=np.float64)
        ax.plot(out[:, 1], out[:, 0], color="tab:red", lw=2.0, label="outbound")
        ax.scatter(out[0, 1], out[0, 0], color="lime", s=70, marker="^",
                   edgecolor="black", zorder=6)
        ax.scatter(out[-1, 1], out[-1, 0], color="gold", s=110, marker="*",
                   edgecolor="black", zorder=6)
    if plan.inbound:
        back = np.asarray(plan.inbound, dtype=np.float64)
        ax.plot(back[:, 1], back[:, 0], color="tab:blue", lw=1.6, ls="--",
                label="return")
    ax.set_xlim(spec.origin[1], spec.origin[1] + spec.size_y)
    ax.set_ylim(spec.origin[0], spec.origin[0] + spec.size_x)
    ax.set_aspect("equal")
    ax.set_xlabel("y [m]")
    ax.set_ylabel("x [m]")
    ax.set_title("Top-down view (grey = buildings)")
    ax.legend(loc="upper right", fontsize=8)


def _plot_altitude_profile(ax: Any, scenario: "CityScenario", plan: Any) -> None:
    if not plan.outbound:
        ax.set_title("altitude profile (no path)")
        return
    out = np.asarray(plan.outbound, dtype=np.float64)
    steps = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))])
    ground = np.array([scenario.terrain.height_at(p[0], p[1]) for p in out])
    ax.plot(steps, out[:, 2], color="tab:red", lw=2.0, label="flight altitude")
    ax.fill_between(steps, ground, color="0.75", label="terrain")
    min_agl = float(scenario.config_summary.get("min_agl", 30.0))
    max_altitude = float(scenario.config_summary.get("max_altitude", out[:, 2].max()))
    ax.plot(steps, ground + min_agl, color="gray", ls="--", lw=0.9,
            label=f"min AGL ({min_agl:.0f} m)")
    ax.axhline(max_altitude, color="black", ls="--", lw=0.9, label="ceiling")
    ax.set_xlabel("distance along outbound path [m]")
    ax.set_ylabel("altitude [m]")
    ax.set_title("Altitude profile of the outbound leg")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)


def _plot_search_summary(ax: Any, plan: Any) -> None:
    ax.axis("off")
    rows = [
        ("planner", plan.planner),
        ("feasible", "yes" if plan.feasible else f"NO ({plan.failure_reason})"),
        ("payload", f"{plan.payload_weight:.2f} kg"),
        ("path length", f"{plan.distance_total_m:.0f} m "
                        f"(out {plan.distance_out_m:.0f} / back {plan.distance_return_m:.0f})"),
        ("energy", f"{plan.energy_total_wh:.1f} Wh "
                   f"(out {plan.energy_out_wh:.1f} / hover {plan.energy_hover_wh:.1f} "
                   f"/ back {plan.energy_return_wh:.1f})"),
        ("flight time", f"{plan.duration_total_s:.0f} s "
                        f"({plan.duration_total_s / 60:.1f} min)"),
        ("expanded nodes", f"{plan.expanded_nodes:,}"),
        ("search runtime", f"{plan.runtime_ms:.0f} ms"),
        ("reserve", f"{plan.reserve_wh:.1f} Wh"),
        ("margin", f"{plan.margin_wh:.1f} Wh"),
        ("waypoints", f"{len(plan.outbound)} out / {len(plan.inbound)} back"),
    ]
    ax.set_title("Plan summary", loc="left")
    for i, (label, value) in enumerate(rows):
        y = 0.95 - i * 0.085
        ax.text(0.02, y, label, fontsize=10, fontweight="bold", va="top")
        ax.text(0.40, y, str(value), fontsize=10, va="top", family="monospace")


def plot_path(
    scenario: "CityScenario",
    plan: Any,
    render_cfg: Mapping[str, Any] | None = None,
) -> Figure:
    """Stage-4 planner figure: 3D path, top-down view, altitude profile, summary."""
    cfg = dict(render_cfg or {})
    figure = plt.figure(figsize=(15.0, 11.0), constrained_layout=True)
    grid = figure.add_gridspec(2, 2)

    _plot_path_3d(figure.add_subplot(grid[0, 0], projection="3d"), scenario, plan, cfg)
    _plot_path_topdown(figure.add_subplot(grid[0, 1]), scenario, plan)
    _plot_altitude_profile(figure.add_subplot(grid[1, 0]), scenario, plan)
    _plot_search_summary(figure.add_subplot(grid[1, 1]), plan)

    figure.suptitle(
        f"MT-BP-LHA*  Stage 4  |  {plan.planner}  |  task {plan.task_id} "
        f"by UAV {plan.uav_id}  |  seed={scenario.seed}",
        fontsize=14,
    )
    return figure


def save_path_figure(
    scenario: "CityScenario",
    plan: Any,
    path: str | Path,
    dpi: int = 200,
    render_cfg: Mapping[str, Any] | None = None,
) -> Path:
    """Render `plot_path` to disk and close the figure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure = plot_path(scenario, plan, render_cfg)
    try:
        figure.savefig(target, dpi=int(dpi), bbox_inches="tight")
    finally:
        plt.close(figure)
    return target


# --------------------------------------------------------------------------- #
# Stage 5 -- whole delivery episode
# --------------------------------------------------------------------------- #
def _uav_colours(uav_ids: Sequence[int]) -> dict[int, Any]:
    cmap = plt.get_cmap("tab10")
    return {uid: cmap(i % 10) for i, uid in enumerate(sorted(uav_ids))}


def _plot_episode_3d(ax: Any, scenario: "CityScenario", episode: Any,
                     colours: Mapping[int, Any]) -> None:
    spec = scenario.spec
    stride = max(1, spec.nx // 40)
    xs = spec.origin[0] + (np.arange(0, spec.nx, stride) + 0.5) * spec.voxel_size
    ys = spec.origin[1] + (np.arange(0, spec.ny, stride) + 0.5) * spec.voxel_size
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    ax.plot_surface(grid_x, grid_y, scenario.terrain.height[::stride, ::stride],
                    cmap="terrain", alpha=0.45, linewidth=0, antialiased=False)

    seen: set[int] = set()
    for mission in episode.missions:
        if not mission.delivery_path:
            continue
        colour = colours.get(mission.assigned_uav, "tab:gray")
        label = None
        if mission.assigned_uav not in seen:
            seen.add(mission.assigned_uav)
            label = f"UAV {mission.assigned_uav}"
        out = np.asarray(mission.delivery_path, dtype=np.float64)
        ax.plot(out[:, 0], out[:, 1], out[:, 2], color=colour, lw=1.8, label=label)
        if mission.return_path:
            back = np.asarray(mission.return_path, dtype=np.float64)
            ax.plot(back[:, 0], back[:, 1], back[:, 2], color=colour, lw=1.0,
                    ls="--", alpha=0.75)

    done = [m for m in episode.missions if m.is_completed and m.delivery_path]
    lost = [m for m in episode.missions if not m.is_completed and m.delivery_path]
    if done:
        pts = np.asarray([m.delivery_path[-1] for m in done], dtype=np.float64)
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color="lime", s=70, marker="*",
                   edgecolor="black", label="completed", zorder=6)
    if lost:
        pts = np.asarray([m.delivery_path[-1] for m in lost], dtype=np.float64)
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color="red", s=70, marker="X",
                   edgecolor="black", label="failed", zorder=6)

    depots = {tuple(m.delivery_path[0]) for m in episode.missions if m.delivery_path}
    if depots:
        pad = np.asarray(sorted(depots), dtype=np.float64)
        ax.scatter(pad[:, 0], pad[:, 1], pad[:, 2], color="black", s=90, marker="^",
                   label="depot", zorder=6)

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("altitude [m]")
    ax.set_zlim(scenario.terrain.min_height, spec.origin[2] + spec.size_z)
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.set_title("Delivery episode -- all sorties (solid = loaded, dashed = empty)")
    ax.view_init(elev=34.0, azim=-58.0)


def _plot_episode_topdown(ax: Any, scenario: "CityScenario", episode: Any,
                          colours: Mapping[int, Any]) -> None:
    spec = scenario.spec
    _draw_buildings_2d(ax, scenario)
    for mission in episode.missions:
        if not mission.delivery_path:
            continue
        colour = colours.get(mission.assigned_uav, "tab:gray")
        out = np.asarray(mission.delivery_path, dtype=np.float64)
        ax.plot(out[:, 1], out[:, 0], color=colour, lw=1.5)
        if mission.return_path:
            back = np.asarray(mission.return_path, dtype=np.float64)
            ax.plot(back[:, 1], back[:, 0], color=colour, lw=0.9, ls="--", alpha=0.7)
        end = out[-1]
        ok = mission.is_completed
        ax.scatter(end[1], end[0], color="lime" if ok else "red", s=70,
                   marker="*" if ok else "X", edgecolor="black", zorder=6)
        ax.annotate(f"T{mission.task_id}", (end[1], end[0]), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlim(spec.origin[1], spec.origin[1] + spec.size_y)
    ax.set_ylim(spec.origin[0], spec.origin[0] + spec.size_x)
    ax.set_aspect("equal")
    ax.set_xlabel("y [m]")
    ax.set_ylabel("x [m]")
    ax.set_title("Top-down view (colour = UAV, star = completed, X = failed)")


def _plot_episode_timeline(ax: Any, episode: Any, colours: Mapping[int, Any]) -> None:
    """A Gantt chart of the sorties: outbound, unload hover, return."""
    rows = sorted({m.assigned_uav for m in episode.missions if m.assigned_uav >= 0})
    if not rows:
        ax.set_title("timeline (nothing was flown)")
        ax.axis("off")
        return
    position = {uid: i for i, uid in enumerate(rows)}
    for mission in episode.missions:
        if mission.depart_time is None or mission.assigned_uav < 0:
            continue
        y = position[mission.assigned_uav]
        colour = colours.get(mission.assigned_uav, "tab:gray")
        start = mission.depart_time
        ax.barh(y, mission.duration_delivery_s, left=start, height=0.5,
                color=colour, edgecolor="black", linewidth=0.4)
        after_out = start + mission.duration_delivery_s
        ax.barh(y, mission.duration_hover_s, left=after_out, height=0.5,
                color="gold", edgecolor="black", linewidth=0.4)
        after_hover = after_out + mission.duration_hover_s
        ax.barh(y, mission.duration_return_s, left=after_hover, height=0.5,
                color=colour, alpha=0.45, edgecolor="black", linewidth=0.4)
        ax.text(start, y + 0.32, f"T{mission.task_id}", fontsize=7)
        if mission.deadline != float("inf") and mission.deadline < 1e8:
            ax.plot([mission.deadline], [y], marker="|", color="red", ms=12, mew=1.4)
    ax.set_yticks(list(position.values()))
    ax.set_yticklabels([f"UAV {uid}" for uid in rows])
    ax.set_xlabel("time [s]")
    ax.set_title("Sortie timeline (gold = unload hover, faded = empty return, "
                 "red bar = deadline)")
    ax.grid(axis="x", alpha=0.25)


def _plot_episode_metrics(ax: Any, episode: Any) -> None:
    ax.axis("off")
    metrics = episode.metrics
    rows = [
        ("completed / total", f"{metrics.get('tasks_completed', 0)} / "
                              f"{metrics.get('tasks_total', 0)}"),
        ("delivered", metrics.get("tasks_delivered", 0)),
        ("failed", metrics.get("tasks_failed", 0)),
        ("completion rate", f"{metrics.get('task_completion_rate', 0.0):.1%}"),
        ("total energy", f"{metrics.get('total_energy_wh', 0.0):.1f} Wh"),
        ("total flight time", f"{metrics.get('total_flight_time_s', 0.0) / 60:.1f} min"),
        ("total distance", f"{metrics.get('total_distance_m', 0.0) / 1000:.2f} km"),
        ("makespan", f"{metrics.get('makespan_s', 0.0) / 60:.1f} min"),
        ("avg delivery time", f"{metrics.get('average_delivery_time_s', 0.0) / 60:.2f} min"),
        ("battery violations", metrics.get("battery_violations", 0)),
        ("stranded UAVs", metrics.get("stranded_uavs", 0)),
        ("deadline violations", metrics.get("deadline_violations", 0)),
        ("energy per task", f"{metrics.get('energy_per_task_wh', 0.0):.1f} Wh"),
        ("energy per kg-km", f"{metrics.get('energy_per_kg_km', 0.0):.1f} Wh"),
        ("mean SoC at home", f"{metrics.get('mean_soc_at_home', 0.0):.1%}"),
        ("workload imbalance", f"{metrics.get('workload_imbalance', 0.0):.2f}"),
        ("expanded nodes", f"{metrics.get('expanded_nodes_total', 0):,}"),
    ]
    ax.set_title("Episode metrics", loc="left")
    for i, (label, value) in enumerate(rows):
        y = 0.97 - i * 0.058
        ax.text(0.02, y, label, fontsize=9.5, fontweight="bold", va="top")
        ax.text(0.46, y, str(value), fontsize=9.5, va="top", family="monospace")


def plot_episode(
    scenario: "CityScenario",
    episode: Any,
    render_cfg: Mapping[str, Any] | None = None,
) -> Figure:
    """Stage-5 figure: all sorties in 3D, top-down, a timeline and the metrics."""
    uav_ids = [m.assigned_uav for m in episode.missions if m.assigned_uav >= 0]
    colours = _uav_colours(uav_ids or [0])

    figure = plt.figure(figsize=(16.0, 11.5), constrained_layout=True)
    grid = figure.add_gridspec(2, 2)
    _plot_episode_3d(figure.add_subplot(grid[0, 0], projection="3d"),
                     scenario, episode, colours)
    _plot_episode_topdown(figure.add_subplot(grid[0, 1]), scenario, episode, colours)
    _plot_episode_timeline(figure.add_subplot(grid[1, 0]), episode, colours)
    _plot_episode_metrics(figure.add_subplot(grid[1, 1]), episode)

    metrics = episode.metrics
    figure.suptitle(
        f"MT-BP-LHA*  Stage 5  |  delivery episode  |  seed={scenario.seed}  |  "
        f"{metrics.get('tasks_completed', 0)}/{metrics.get('tasks_total', 0)} completed"
        f"  |  {metrics.get('total_energy_wh', 0.0):.0f} Wh",
        fontsize=14,
    )
    return figure


def save_episode_figure(
    scenario: "CityScenario",
    episode: Any,
    path: str | Path,
    dpi: int = 200,
    render_cfg: Mapping[str, Any] | None = None,
) -> Path:
    """Render `plot_episode` to disk and close the figure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure = plot_episode(scenario, episode, render_cfg)
    try:
        figure.savefig(target, dpi=int(dpi), bbox_inches="tight")
    finally:
        plt.close(figure)
    return target


# --------------------------------------------------------------------------- #
# Stage 12 -- not implemented yet.
# --------------------------------------------------------------------------- #
def plot_battery_profile(*args: Any, **kwargs: Any) -> None:
    raise NotImplementedError("Stage 12: battery-vs-time profile")


def plot_allocation_gantt(*args: Any, **kwargs: Any) -> None:
    raise NotImplementedError("Stage 12: task-allocation Gantt chart")


def plot_comparison(*args: Any, **kwargs: Any) -> None:
    raise NotImplementedError("Stage 12: baseline comparison bar/box plots")
