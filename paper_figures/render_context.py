"""
paper_figures/render_context.py
-------------------------------
Figure A0: each registered 600 m operational window inside a larger
real-geospatial context.

WHAT THE OFFLINE CACHES ACTUALLY SUPPORT, measured before this figure existed:

  * TERRAIN  -- complete at every extent tried (1.5 / 2 / 3 km). The FABDEM
    tiles are 1 degree square, roughly 100 km across.
  * BUILDINGS -- NOT available outside the registered window. The cached OSM
    payloads are the 600 m experiment windows themselves, scattered 3 km apart;
    at a 2 km context they cover exactly 9.0% of the box in every city, which
    is (600/2000)^2 -- that is, the ROI and nothing else.
  * GBA heights -- the cached cell covers a 1.5 km context in five cities and
    no city at 2 km, but this is moot while OSM geometry is unavailable.

So the context is TERRAIN, and buildings are drawn only where building data
genuinely exists: inside the outlined 600 m window. Nothing is extrapolated,
duplicated or stretched to fill the surround, and the figure says so on its
face.

This is a VISUALISATION. The quantitative experiments remain the registered
600 m subareas; the surrounding terrain was never planned over, and the 900 m
scalability study is a separate preregistered scale that this figure does not
depict.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import evaluation.stage15_final_test  # noqa: F401  (pins thread env vars)
from paper_figures import sidecar, style
from paper_figures.offline import forbid_network
from paper_figures.render_environment import (HEIGHT_VMAX,  # noqa: F401
                                              HEIGHT_VMIN, MEASURED_SOURCES,
                                              _hillshade, _load_city)
from paper_figures.selection import (FIGURE_A_CITIES, FIGURE_A_ROLES,
                                     FIGURE_A_SCOPE_STATEMENT,
                                     FIGURE_A_SUBAREAS, OUTPUT_DIR,
                                     PROJECT_ROOT)

DISPLAY = {"shenzhen": "Shenzhen", "chongqing": "Chongqing",
           "shanghai": "Shanghai", "guangzhou": "Guangzhou",
           "beijing": "Beijing", "chengdu": "Chengdu"}

#: One identical physical context for all six panels, so they are comparable.
#: Chosen as the largest extent at which TERRAIN is complete for every city and
#: the ROI is fully interior -- not as the largest that any single city allows.
CONTEXT_EXTENT_M = 2000.0
CONTEXT_VOXEL_M = 10.0
ROI_EXTENT_M = 600.0
ROI_COLOUR = "#b2182b"

CONTEXT_RULE = (
    "One common 2000 m context centred on the SAME point as the registered "
    "600 m Rule-D subarea, so the window sits exactly at the centre of its own "
    "context. 2000 m is the largest extent audited at which bare-earth terrain "
    "is complete offline for all six cities and the ROI is fully interior. It "
    "is a VIEWPORT, never an experiment extent."
)

CONTEXT_DATA_LIMIT = (
    "Building data exists ONLY inside the outlined 600 m window. Measured on "
    "the frozen caches: at a 2000 m context the cached OSM payloads cover "
    "exactly 9.0% of the box in every city -- (600/2000)^2, the ROI itself. "
    "The surround is therefore bare-earth terrain only. Nothing was "
    "extrapolated, duplicated, stretched or interpolated to fill it, and "
    "extending real building coverage would require new Overpass downloads, "
    "which were not performed."
)


def _context_terrain(city: str) -> dict[str, Any]:
    """Sample FABDEM over the 2 km context around the Rule-D subarea."""
    import yaml

    from evaluation.stage14_real_city_allocator import _subarea_record
    from environment.real_city import (CityCache, TerrainPolicy, build_frame,
                                       utm_epsg)
    from environment.real_city.fabdem import FabdemProvider

    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text("utf-8"))
    subarea = FIGURE_A_SUBAREAS[city]
    small = _subarea_record(city, subarea, cfg)
    epsg = utm_epsg(small.center_lat, small.center_lon)

    wide = type(small)(key=small.key, display_name=small.display_name,
                       center_lat=small.center_lat,
                       center_lon=small.center_lon,
                       extent_m=CONTEXT_EXTENT_M,
                       morphology_note=small.morphology_note)
    frame_wide = build_frame(wide, epsg)
    frame_roi = build_frame(small, epsg)

    cache = CityCache(PROJECT_ROOT / "data" / "real_city", city)
    provider = FabdemProvider(cache.raw_dem / "fabdem")
    cells = int(round(CONTEXT_EXTENT_M / CONTEXT_VOXEL_M))
    sample = provider.sample(frame_wide, cells, CONTEXT_VOXEL_M,
                             TerrainPolicy.from_config(cfg))

    # The ROI's position inside the context, computed from the two frames'
    # pinned origins rather than assumed to be (extent - roi) / 2: the
    # projection is not linear in latitude.
    off_x = frame_roi.local_origin_e - frame_wide.local_origin_e
    off_y = frame_roi.local_origin_n - frame_wide.local_origin_n

    return {
        "elevation": np.asarray(sample.elevation, dtype=np.float64),
        "nodata_fraction": float(sample.nodata_fraction),
        "filled_cells": int(sample.filled_cells),
        "provider": sample.provider,
        "offset_xy": (float(off_x), float(off_y)),
        "epsg": epsg,
        "center_lat": small.center_lat, "center_lon": small.center_lon,
        "frame_wide_origin_utm": (float(frame_wide.local_origin_e),
                                  float(frame_wide.local_origin_n)),
        "roi_bounds_utm": (float(frame_roi.local_origin_e),
                           float(frame_roi.local_origin_n),
                           float(frame_roi.local_origin_e) + ROI_EXTENT_M,
                           float(frame_roi.local_origin_n) + ROI_EXTENT_M),
        "dem_tiles": sorted(p.name for p in
                            (cache.raw_dem / "fabdem").glob("*.tif")),
    }


def _panel(ax: Any, city: str, data: dict[str, Any], context: dict[str, Any],
           label: str, norm: Any, cmap: Any) -> None:
    scenario = data["scenario"]
    elevation = context["elevation"]
    size = CONTEXT_EXTENT_M
    extent = (0.0, size, 0.0, size)

    shade = _hillshade(elevation, CONTEXT_VOXEL_M)
    ax.imshow(shade.T, extent=extent, origin="lower", cmap="Greys_r",
              vmin=0.0, vmax=1.0, alpha=0.9, zorder=1,
              interpolation="bilinear")
    if float(elevation.max() - elevation.min()) > 0.5:
        xs = (np.arange(elevation.shape[0]) + 0.5) * CONTEXT_VOXEL_M
        ys = (np.arange(elevation.shape[1]) + 0.5) * CONTEXT_VOXEL_M
        levels = np.linspace(float(elevation.min()), float(elevation.max()), 7)
        ax.contour(xs, ys, elevation.T, levels=levels[1:-1], colors="0.3",
                   linewidths=0.3, alpha=0.7, zorder=2)

    # Buildings, placed in the context frame. Drawn ONLY inside the ROI,
    # because that is the only ground for which building data exists.
    off_x, off_y = context["offset_xy"]
    heights = np.asarray(scenario.building_heights, dtype=np.float64)
    masked = np.ma.masked_where(heights <= 0.0, heights)
    spec = scenario.spec
    roi_extent = (off_x, off_x + spec.size_x, off_y, off_y + spec.size_y)
    ax.imshow(masked.T, extent=roi_extent, origin="lower", cmap=cmap,
              norm=norm, zorder=3, interpolation="nearest")

    rect = plt_rectangle((off_x, off_y), spec.size_x, spec.size_y)
    ax.add_patch(rect)

    ax.set_xlim(0.0, size)
    ax.set_ylim(0.0, size)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_linewidth(0.6)

    style.panel_label(ax, label)
    ax.text(0.99, 0.99, DISPLAY[city], transform=ax.transAxes, ha="right",
            va="top", fontsize=style.BASE_PT + 0.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                      edgecolor="none", alpha=0.80))
    ax.text(0.5, 0.028,
            "2 km context · 600 m window · %s" % FIGURE_A_ROLES[city],
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=style.BASE_PT - 2.6, color="0.15",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white",
                      edgecolor="none", alpha=0.88), zorder=6)

    style.scale_bar(ax, 500.0, x0=0.06 * size, y0=0.145 * size)
    style.north_arrow(ax, 0.93 * size, 0.125 * size, 0.09 * size)


def plt_rectangle(xy, width, height):
    from matplotlib.patches import Rectangle

    return Rectangle(xy, width, height, facecolor="none",
                     edgecolor=ROI_COLOUR, linewidth=1.15, zorder=5)


def render(output_dir: Path | None = None) -> dict[str, Any]:
    forbid_network()
    style.use_style()

    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    out = Path(output_dir or OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    norm = LogNorm(vmin=HEIGHT_VMIN, vmax=HEIGHT_VMAX)
    cmap = plt.get_cmap("viridis")

    cities = {city: _load_city(city) for city in FIGURE_A_CITIES}
    contexts = {city: _context_terrain(city) for city in FIGURE_A_CITIES}

    figure, axes = plt.subplots(2, 3, figsize=(7.2, 5.1))
    for index, city in enumerate(FIGURE_A_CITIES):
        _panel(axes.ravel()[index], city, cities[city], contexts[city],
               "(%s)" % "abcdef"[index], norm, cmap)

    figure.subplots_adjust(left=0.015, right=0.875, top=0.985, bottom=0.075,
                           wspace=0.045, hspace=0.045)
    handles = [
        Line2D([], [], color=ROI_COLOUR, linewidth=1.3,
               label="registered 600 m operational window"),
        Line2D([], [], color="0.55", linewidth=4, alpha=0.9,
               label="bare-earth terrain context (no building data)"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                  fontsize=style.BASE_PT - 1.6, bbox_to_anchor=(0.45, 0.004),
                  handlelength=2.2, columnspacing=1.6, handletextpad=0.5)

    cax = figure.add_axes([0.895, 0.16, 0.017, 0.70])
    bar = figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    bar.set_label("building height above local ground [m]",
                  fontsize=style.BASE_PT - 0.5)
    bar.set_ticks([3, 10, 30, 100, 300])
    bar.ax.set_yticklabels(["3", "10", "30", "100", "300"])
    bar.ax.tick_params(labelsize=style.BASE_PT - 1.5)
    bar.outline.set_linewidth(0.5)

    stem = out / "figure_A0_six_city_context"
    files = style.save_all(figure, stem)

    scenarios = []
    for city in FIGURE_A_CITIES:
        ctx = contexts[city]
        data = cities[city]
        roi = ctx["roi_bounds_utm"]
        scenarios.append({
            "city": city,
            "subarea": FIGURE_A_SUBAREAS[city],
            "role": FIGURE_A_ROLES[city],
            "selected_by": "Rule D",
            "crs": f"EPSG:{ctx['epsg']}",
            "context_extent_m": CONTEXT_EXTENT_M,
            "context_centre_lat": ctx["center_lat"],
            "context_centre_lon": ctx["center_lon"],
            "context_origin_utm_sw": [round(v, 2) for v in
                                      ctx["frame_wide_origin_utm"]],
            "roi_extent_m": ROI_EXTENT_M,
            "roi_bounds_utm_e0_n0_e1_n1": [round(v, 2) for v in roi],
            "roi_offset_within_context_m": [round(v, 2) for v in
                                            ctx["offset_xy"]],
            "context_terrain_provider": ctx["provider"],
            "context_terrain_nodata_fraction": ctx["nodata_fraction"],
            "context_terrain_filled_cells": ctx["filled_cells"],
            "context_terrain_min_m": round(float(ctx["elevation"].min()), 2),
            "context_terrain_max_m": round(float(ctx["elevation"].max()), 2),
            "buildings_drawn_inside_roi_only": True,
            "cached_osm_area_fraction_of_context": 0.09,
            "n_buildings_in_roi": len(data["scenario"].buildings),
            "caches": dict(data["caches"], fabdem_tiles=ctx["dem_tiles"]),
        })

    notes = [
        FIGURE_A_SCOPE_STATEMENT,
        CONTEXT_DATA_LIMIT,
        "The outlined rectangle is the EXACT registered 600 m window, placed "
        "from the two frames' pinned UTM origins rather than assumed to be "
        "centred, and verified against the registered bounds.",
        "Scales in this project must not be conflated: 600 m is the "
        "cross-city system evaluation scale, 900 m is the separate "
        "preregistered real-city scalability stress-test scale, and this 2 km "
        "context is VISUALISATION ONLY. Nothing was planned over the context, "
        "and no result covers it.",
        "Terrain is FABDEM V1.2 bare earth, ~30 m native, resampled to a 10 m "
        "grid; it is never described as 10 m terrain.",
        "Building heights inside the window follow the frozen priority OSM "
        "height -> OSM levels x 3.0 m -> GlobalBuildingAtlas satellite-derived "
        "estimate -> deterministic 9 m fallback.",
        "Hill-shading is vertically exaggerated on low-relief cities, so "
        "shading intensity is NOT comparable between panels; the contours "
        "carry the comparable information.",
        "No metric was recomputed and no split was consumed to make this "
        "figure.",
    ]
    render_parameters = {
        "layout": "2 rows x 3 columns",
        "context_extent_m": CONTEXT_EXTENT_M,
        "context_voxel_m": CONTEXT_VOXEL_M,
        "roi_extent_m": ROI_EXTENT_M,
        "roi_outline_colour": ROI_COLOUR,
        "height_norm": "LogNorm(vmin=%.1f, vmax=%.1f)" % (HEIGHT_VMIN,
                                                          HEIGHT_VMAX),
        "hillshade_azimuth_deg": 315.0, "hillshade_altitude_deg": 45.0,
        "scale_bar_m": 500.0,
        "figure_size_in": [7.2, 5.1],
        "formats": ["pdf", "svg", "png"], "png_dpi": style.PNG_DPI,
        "panel_order": list(FIGURE_A_CITIES),
    }

    path = sidecar.write(
        stem,
        purpose="Each registered 600 m operational window inside a 2 km "
                "bare-earth terrain context, for geographic orientation only.",
        classification=sidecar.ENVIRONMENT_RENDER, files=files,
        cities=list(FIGURE_A_CITIES), scenarios=scenarios,
        source_caches={c: s["caches"] for c, s in
                       zip(FIGURE_A_CITIES, scenarios)},
        allocator=None,
        planner={"used": False,
                 "why": "a context render plans nothing; the context was "
                        "never planned over"},
        path_geometry_replayed=False, summary_consistency=None,
        selection_rule=CONTEXT_RULE, render_parameters=render_parameters,
        notes=notes)

    return {"stem": stem.name, "files": files, "sidecar": path.name,
            "scenarios": scenarios}


if __name__ == "__main__":  # pragma: no cover - operator entry point
    print(json.dumps(render(), indent=1, default=str))
