"""
paper_figures/render_environment.py
-----------------------------------
Figure A: the six-city real-geospatial overview.

Two variants of the same frozen content, same selection rule, same scales:

  * ``figure_A_six_city_environment``  -- 2x3 plan view. Hill-shaded bare-earth
    terrain under the rasterised building-height field, which is exactly the
    structure the planner occupies. Best for comparing morphology.
  * ``figure_A2_six_city_3d``          -- 2x3 oblique view of the same data.

Both read ONLY the frozen offline caches (OSM / FABDEM / GBA) through the
unmodified importer, under a network guard. Nothing is planned, scored or
recomputed here.

One panel per city, drawn from that city's OWN registered subareas and chosen
by Rule D in ``selection.py`` -- a provenance floor plus closeness to the city's
median morphology. These are REPRESENTATIVE registered subareas for
visualisation; they do not redefine any split and each city's experiments span
all six of its subareas.

Height provenance is shown, not just footnoted: every panel prints its share of
measured heights, and a panel whose heights are mostly the deterministic 9 m
fallback is flagged in red, because on some subareas the fallback dominates and
a reader must be able to see that.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any

import numpy as np

import evaluation.stage15_final_test  # noqa: F401  (pins thread env vars)
from paper_figures import sidecar, style
from paper_figures.offline import forbid_network
from paper_figures.selection import (FIGURE_A_AXES, FIGURE_A_CITIES,
                                     FIGURE_A_MEASURED_FLOOR, FIGURE_A_ROLES,
                                     FIGURE_A_RULE, FIGURE_A_RULE_D_EVALUATION,
                                     FIGURE_A_RULE_PREVIOUS,
                                     FIGURE_A_SCOPE_STATEMENT,
                                     FIGURE_A_SUBAREAS, OUTPUT_DIR,
                                     PROJECT_ROOT, RENDER, figure_a_panels)

DISPLAY = {"shenzhen": "Shenzhen", "chongqing": "Chongqing",
           "shanghai": "Shanghai", "guangzhou": "Guangzhou",
           "beijing": "Beijing", "chengdu": "Chengdu"}

#: Shared logarithmic height scale. Building heights in these six windows span
#: 2.4 m to 301 m; a linear scale would collapse five cities into one colour.
HEIGHT_VMIN = 2.5
HEIGHT_VMAX = 320.0

MEASURED_SOURCES = ("osm_height", "osm_levels", "gba_estimated")

#: Figure A2 only. A building box is drawn from the lowest real terrain under
#: its own footprint; this sinks that hidden base by a further 4 cm purely so a
#: box face never lands exactly coplanar with the ground surface, which
#: matplotlib's painter's-algorithm 3D renders as z-fighting. It moves no roof,
#: no height, no terrain value and no colour, and is 0.03% of the panel span.
GROUND_SINK_M = 0.04


def _load_city(city: str) -> dict[str, Any]:
    """Build one subarea from cache and collect everything the panels need."""
    import yaml

    from evaluation.stage12b_gba_build import load_cache
    from evaluation.stage14_real_city_allocator import (EXTENT_M,
                                                        _build_city,
                                                        _subarea_record)
    from environment.real_city import (CityCache, HeightPolicy, ImportSpec,
                                       NullGbaHeights, TerrainPolicy,
                                       build_frame, parse_overpass_json)

    subarea = FIGURE_A_SUBAREAS[city]
    cfg, spec, small, frame, result = _build_city(city, subarea)
    scenario = result.scenario

    # Re-read the parse step purely to recover per-building height provenance,
    # which the import result does not carry forward.
    raw_cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "default.yaml").read_text("utf-8"))
    small2 = _subarea_record(city, subarea, raw_cfg)
    spec2 = ImportSpec(city=small2, voxel_size=10.0,
                       height_policy=HeightPolicy.from_config(raw_cfg),
                       terrain_policy=TerrainPolicy.from_config(raw_cfg))
    frame2 = build_frame(small2, spec2.epsg)
    cache = CityCache(PROJECT_ROOT / "data" / "real_city", city)
    marker = (cache.raw_osm
              / f"s14_{city}_{int(EXTENT_M)}_{subarea}.json")
    gba, _ = load_cache(city, frame2)
    features, _ = parse_overpass_json(marker.read_bytes(), spec2.height_policy,
                                      gba=gba or NullGbaHeights())
    sources = collections.Counter(getattr(f, "height_source", "?")
                                  for f in features)
    measured = sum(sources[k] for k in MEASURED_SOURCES)

    dem_tiles = sorted(p.name for p in (cache.raw_dem / "fabdem").glob("*.tif"))
    gba_files = sorted(p.name for p in (cache.root / "raw" / "gba").glob("*.json"))

    return {
        "city": city,
        "scenario": scenario,
        "result": result,
        "epsg": spec.epsg,
        "center_lat": small.center_lat,
        "center_lon": small.center_lon,
        "height_sources": dict(sources),
        "n_features": len(features),
        "measured_heights": int(measured),
        "fallback_heights": int(sources.get("fallback", 0)),
        "caches": {
            "osm": marker.relative_to(PROJECT_ROOT).as_posix(),
            "fabdem_tiles": dem_tiles,
            "gba_cells": gba_files,
            "gba_attached": bool(gba),
        },
    }


def _hillshade(height: np.ndarray, voxel: float) -> np.ndarray:
    from matplotlib.colors import LightSource

    relief = float(height.max() - height.min())
    # Exaggerate only enough to make a 4 m delta city legible; recorded in the
    # sidecar so the shading is never mistaken for measured relief.
    exaggeration = 1.0 if relief > 40.0 else max(1.0, 40.0 / max(relief, 1e-6))
    source = LightSource(azdeg=315.0, altdeg=45.0)
    return source.hillshade(height * exaggeration, dx=voxel, dy=voxel)


def _panel_plan(ax: Any, data: dict[str, Any], label: str, norm: Any,
                cmap: Any) -> Any:
    scenario = data["scenario"]
    spec = scenario.spec
    terrain = scenario.terrain.height
    heights = np.asarray(scenario.building_heights, dtype=np.float64)

    x0, y0 = spec.origin[0], spec.origin[1]
    x1, y1 = x0 + spec.size_x, y0 + spec.size_y
    extent = (x0, x1, y0, y1)

    shade = _hillshade(terrain, spec.voxel_size)
    ax.imshow(shade.T, extent=extent, origin="lower", cmap="Greys_r",
              vmin=0.0, vmax=1.0, alpha=0.85, zorder=1, interpolation="bilinear")

    masked = np.ma.masked_where(heights <= 0.0, heights)
    image = ax.imshow(masked.T, extent=extent, origin="lower", cmap=cmap,
                      norm=norm, zorder=2, interpolation="nearest")

    # Terrain contours: relief is a first-class variable in this comparison and
    # must not be readable from the greyscale alone.
    levels = np.linspace(float(terrain.min()), float(terrain.max()), 6)
    if float(terrain.max() - terrain.min()) > 0.5:
        xs = x0 + (np.arange(spec.nx) + 0.5) * spec.voxel_size
        ys = y0 + (np.arange(spec.ny) + 0.5) * spec.voxel_size
        ax.contour(xs, ys, terrain.T, levels=levels[1:-1], colors="0.25",
                   linewidths=0.35, alpha=0.75, zorder=3)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_linewidth(0.6)

    style.panel_label(ax, label)
    ax.text(0.99, 0.99, DISPLAY[data["city"]], transform=ax.transAxes,
            ha="right", va="top", fontsize=style.BASE_PT + 0.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                      edgecolor="none", alpha=0.78))

    relief = float(terrain.max() - terrain.min())
    measured, total = data["measured_heights"], data["n_features"]
    frac = measured / total if total else 0.0
    # The building count is the RASTERISED count -- what the panel actually
    # draws and what the planner occupies. It can differ from the parsed
    # feature count when a footprint is clipped at the window edge (Shenzhen:
    # 7 parsed, 6 drawn), so the measured-height share is given as a
    # percentage rather than a ratio over a denominator that is not on screen.
    drawn = len(scenario.buildings)
    caption = (f"relief {relief:.0f} m · {drawn} bldg · "
               f"{100.0 * frac:.0f}% measured heights")
    ax.text(0.5, 0.028, caption, transform=ax.transAxes, ha="center",
            va="bottom", fontsize=style.BASE_PT - 2.6,
            color="#8a1c1c" if frac < 0.5 else "0.15",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white",
                      edgecolor="#8a1c1c" if frac < 0.5 else "none",
                      linewidth=0.4, alpha=0.88), zorder=7)

    style.scale_bar(ax, RENDER["figure_a"]["scale_bar_m"],
                    x0=x0 + 0.07 * spec.size_x, y0=y0 + 0.165 * spec.size_y)
    style.north_arrow(ax, x1 - 0.09 * spec.size_x, y0 + 0.145 * spec.size_y,
                      0.10 * spec.size_y)
    return image


def _panel_3d(ax: Any, data: dict[str, Any], label: str, norm: Any,
              cmap: Any, span_m: float) -> int:
    """One oblique panel on a SHARED above-ground axis.

    Everything is drawn relative to the panel's own lowest ground, so all six
    z-axes run 0..span_m and vertical exaggeration is identical. Buildings
    taller than the span are clipped at it and counted, because a shared axis
    is worth more here than showing one 301 m tower at full height -- the plan
    view and the colour scale both carry the true heights.
    """
    scenario = data["scenario"]
    spec = scenario.spec
    terrain = np.asarray(scenario.terrain.height, dtype=np.float64)
    base = float(terrain.min())
    voxel = spec.voxel_size
    ox, oy = spec.origin[0], spec.origin[1]

    # Full-resolution surface. A subsampled mesh is a COARSER surface than the
    # one the buildings are referenced to, so at a sharp elevation step the
    # drawn ground crossed boxes that the data never intersects.
    xs = ox + (np.arange(spec.nx) + 0.5) * voxel
    ys = oy + (np.arange(spec.ny) + 0.5) * voxel
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    # Opaque. matplotlib's 3D axes sort whole artists (painter's algorithm) and
    # have no depth buffer, so a semi-transparent ground plane shows the boxes
    # through itself and reads as interpenetration.
    # The axes are created with `computed_zorder=False`, so these explicit
    # zorders decide the order. matplotlib's automatic 3D ordering sorts whole
    # ARTISTS by depth and has no depth buffer, so one large opaque ground
    # surface can win the sort and hide every building behind it -- which is
    # what a dense opaque surface did to Beijing and Guangzhou. From a fixed
    # camera above the terrain the ground is always behind the buildings, so
    # stating that directly is both correct and stable.
    ax.plot_surface(gx, gy, terrain - base, color="0.74", alpha=1.0,
                    linewidth=0, antialiased=False, shade=True, zorder=0)

    clipped = 0
    buildings = sorted(scenario.buildings, key=lambda b: b.height, reverse=True)
    if buildings:
        bottoms, draw_heights = [], []
        for b in buildings:
            # `Building.ground_height` is sampled at ONE point, the footprint's
            # bounding-box centroid, so on any slope the real terrain rises
            # above that base somewhere under the building -- measured true of
            # every building in all six panels. Draw each box from the LOWEST
            # real terrain under its own footprint instead, so it meets the
            # ground it stands on. The ROOF stays at the true
            # `ground_height + height` and the colour still encodes the true
            # `b.height`: only the box's hidden lower extent changes.
            ix0 = max(0, int(np.floor((b.x_min - ox) / voxel)))
            ix1 = min(spec.nx, max(ix0 + 1,
                                   int(np.ceil((b.x_max - ox) / voxel))))
            iy0 = max(0, int(np.floor((b.y_min - oy) / voxel)))
            iy1 = min(spec.ny, max(iy0 + 1,
                                   int(np.ceil((b.y_max - oy) / voxel))))
            foot_min = float(terrain[ix0:ix1, iy0:iy1].min())
            roof = b.ground_height + b.height - base
            bottom = min(foot_min - base - GROUND_SINK_M, roof)
            if roof > span_m:
                clipped += 1
            top = min(roof, span_m)
            bottoms.append(bottom)
            draw_heights.append(max(top - bottom, 0.0))
        colours = cmap(norm([b.height for b in buildings]))
        ax.bar3d([b.x_min for b in buildings], [b.y_min for b in buildings],
                 bottoms,
                 [b.x_max - b.x_min for b in buildings],
                 [b.y_max - b.y_min for b in buildings],
                 draw_heights,
                 color=colours, alpha=1.0, shade=True, zsort="max",
                 edgecolor="0.25", linewidth=0.12, zorder=2)

    ax.set_zlim(0.0, span_m)
    ax.set_xlim(spec.origin[0], spec.origin[0] + spec.size_x)
    ax.set_ylim(spec.origin[1], spec.origin[1] + spec.size_y)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_zticks([0.0, span_m / 2.0, span_m])
    ax.set_zticklabels(["0", "%g" % (span_m / 2.0), "%g" % span_m])
    ax.tick_params(axis="z", labelsize=style.BASE_PT - 2.2, pad=-1.0)
    ax.view_init(elev=RENDER["figure_a"]["view_elev_deg"],
                 azim=RENDER["figure_a"]["view_azim_deg"])
    try:
        ax.set_box_aspect((1.0, 1.0, 0.52))
    except Exception:                              # pragma: no cover
        pass
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_alpha(0.0)
    ax.grid(False)

    style.panel_label(ax, label, three_d=True, x=0.00, y=1.02)
    note = f"ground {float(terrain.min()):.0f}–{float(terrain.max()):.0f} m"
    if clipped:
        note += f" · {clipped} above {span_m:g} m clipped"
    ax.text2D(0.5, 1.02, DISPLAY[data["city"]], transform=ax.transAxes,
              ha="center", va="bottom", fontsize=style.BASE_PT + 0.5,
              fontweight="bold")
    ax.text2D(0.5, -0.04, note, transform=ax.transAxes, ha="center", va="top",
              fontsize=style.BASE_PT - 2.2, color="0.25")
    return clipped


def render(output_dir: Path | None = None,
           variants: tuple[str, ...] = ("plan", "3d")) -> dict[str, Any]:
    """Render the requested Figure A variants and write their sidecars.

    ``variants`` exists so one panel style can be corrected without
    rewriting the other's files. matplotlib output is not byte-stable
    across runs, so re-saving an unchanged figure would still appear as
    a modification.
    """
    unknown = set(variants) - {"plan", "3d"}
    if unknown:
        raise ValueError("unknown variant(s): %s" % sorted(unknown))
    forbid_network()
    style.use_style()

    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    out = Path(output_dir or OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    cities = [_load_city(city) for city in FIGURE_A_CITIES]
    norm = LogNorm(vmin=HEIGHT_VMIN, vmax=HEIGHT_VMAX)
    cmap = plt.get_cmap("viridis")

    scenarios = []
    for data in cities:
        city = data["city"]
        scenario = data["scenario"]
        spec = scenario.spec
        terrain = scenario.terrain.height
        heights = np.asarray(scenario.building_heights, dtype=np.float64)
        covered = int((heights > 0.0).sum())
        n_feat = data["n_features"]
        sources = data["height_sources"]
        bh = [b.height for b in scenario.buildings]

        def _share(*keys):
            return (round(sum(sources.get(k, 0) for k in keys) / n_feat, 4)
                    if n_feat else 0.0)

        scenarios.append({
            "city": city,
            "subarea": FIGURE_A_SUBAREAS[city],
            "role": FIGURE_A_ROLES[city],
            "selected_by": "Rule D",
            "rule_d_evaluation": FIGURE_A_RULE_D_EVALUATION[city],
            "extent_m": float(spec.size_x),
            "crs": f"EPSG:{data['epsg']}",
            "center_lat": data["center_lat"], "center_lon": data["center_lon"],

            # --- derived morphology, measured on this render -------------- #
            "n_features_parsed": n_feat,
            "n_buildings_rasterised": len(scenario.buildings),
            "footprint_coverage_ratio": round(covered / int(heights.size), 6),
            "covered_cells": covered,
            "total_cells": int(heights.size),
            "occupancy_ratio": round(float(scenario.voxel_map.occupancy_ratio), 6),
            "building_height_min_m": round(min(bh), 2) if bh else None,
            "building_height_median_m": round(
                float(np.median(bh)), 2) if bh else None,
            "building_height_max_m": round(max(bh), 2) if bh else None,
            "terrain_min_m": round(float(terrain.min()), 2),
            "terrain_max_m": round(float(terrain.max()), 2),
            "terrain_relief_m": round(float(terrain.max() - terrain.min()), 2),
            # A large share of cells at exactly 0 m is FABDEM reporting a water
            # surface at the EGM2008 datum. It is SOURCE DATA, not nodata --
            # the importer fills nothing and refuses excess nodata -- but it
            # means part of such a panel is flat because it is not land, and
            # its relief figure spans a land-to-water step. No water mask
            # exists in this pipeline, so the cause is reported as a
            # measurement and never labelled on the artwork.
            "terrain_cells_at_zero_fraction": round(
                float((terrain <= 0.01).mean()), 4),

            # --- height provenance ---------------------------------------- #
            "height_sources": sources,
            "measured_height_fraction": _share("osm_height", "osm_levels",
                                               "gba_estimated"),
            "osm_derived_fraction": _share("osm_height", "osm_levels"),
            "gba_estimated_fraction": _share("gba_estimated"),
            "fallback_fraction": _share("fallback"),

            "caches": data["caches"],
        })

    # ---------------------------------------------------------------- plan --
    stem_plan = files_plan = None
    image = None
    if "plan" in variants:
        figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.9))
        image = None
        for index, (ax, data) in enumerate(zip(axes.ravel(), cities)):
            image = _panel_plan(ax, data, "(%s)" % "abcdef"[index], norm, cmap)
        figure.subplots_adjust(left=0.015, right=0.875, top=0.985, bottom=0.015,
                               wspace=0.045, hspace=0.045)
        cax = figure.add_axes([0.895, 0.14, 0.017, 0.72])
        bar = figure.colorbar(image, cax=cax)
        bar.set_label("building height above local ground [m]",
                      fontsize=style.BASE_PT - 0.5)
        bar.set_ticks([3, 10, 30, 100, 300])
        bar.ax.set_yticklabels(["3", "10", "30", "100", "300"])
        bar.ax.tick_params(labelsize=style.BASE_PT - 1.5)
        bar.outline.set_linewidth(0.5)

        stem_plan = out / "figure_A_six_city_environment"
        files_plan = style.save_all(figure, stem_plan)

    # ------------------------------------------------------------------ 3d --
    span = 120.0
    stem_3d = files_3d = None
    clipped_total = {}
    if "3d" in variants:
        figure3d = plt.figure(figsize=(7.2, 4.6))
        clipped_total = {}
        for index, data in enumerate(cities):
            ax = figure3d.add_subplot(2, 3, index + 1, projection="3d",
                                  computed_zorder=False)
            clipped_total[data["city"]] = _panel_3d(
                ax, data, "(%s)" % "abcdef"[index], norm, cmap, span)
        figure3d.subplots_adjust(left=0.0, right=0.875, top=0.94, bottom=0.11,
                                 wspace=0.02, hspace=0.30)
        figure3d.text(0.44, 0.012,
                      "vertical axis: height above each panel's own lowest ground "
                      "[m]; identical 0–120 m span in every panel",
                      ha="center", va="bottom", fontsize=style.BASE_PT - 2.0,
                      color="0.3")
        cax3 = figure3d.add_axes([0.895, 0.18, 0.017, 0.62])
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        bar3 = figure3d.colorbar(mappable, cax=cax3)
        bar3.set_label("building height above local ground [m]",
                       fontsize=style.BASE_PT - 0.5)
        bar3.set_ticks([3, 10, 30, 100, 300])
        bar3.ax.set_yticklabels(["3", "10", "30", "100", "300"])
        bar3.ax.tick_params(labelsize=style.BASE_PT - 1.5)
        bar3.outline.set_linewidth(0.5)

        stem_3d = out / "figure_A2_six_city_3d"
        files_3d = style.save_all(figure3d, stem_3d)

    notes = [
        FIGURE_A_SCOPE_STATEMENT,
        "Panel subareas are selected by RULE D, frozen before rendering: a "
        "height-provenance floor of %.2f, then closeness to the city's own "
        "median on %s, ties to the lowest subarea index. Selected: %s."
        % (FIGURE_A_MEASURED_FLOOR, ", ".join(FIGURE_A_AXES),
           ", ".join("%s s%d" % (c, FIGURE_A_SUBAREAS[c])
                     for c in FIGURE_A_CITIES)),
        "Superseded rule, kept for audit: " + FIGURE_A_RULE_PREVIOUS,
        "Every panel is drawn from one of ITS OWN city's six registered "
        "subareas, so no panel crosses a train / validation / unseen-test "
        "role.",
        "Terrain is FABDEM V1.2 bare earth, ~30 m native, resampled to the "
        "10 m planning grid; it is never described as 10 m terrain.",
        "Building heights follow the frozen priority OSM height -> OSM levels "
        "x 3.0 m -> GlobalBuildingAtlas satellite-derived estimate -> "
        "deterministic 9 m fallback. GBA heights are estimates, never surveyed "
        "or cadastral.",
        "Building height uses a shared LOGARITHMIC colour scale because the "
        "six windows span 2.4 m to 301 m; a linear scale collapses five "
        "cities into one colour.",
        "Plan view: hill-shading is vertically exaggerated on low-relief "
        "cities so a 4 m delta remains legible, so shading intensity is NOT "
        "comparable between panels. Contour lines and the printed relief "
        "figure carry the comparable information.",
        "3-D view: every panel uses the SAME 120 m vertical span above its own "
        "local ground, so vertical exaggeration is identical across cities. "
        "Chongqing and Guangzhou contain buildings taller than that span and "
        "are clipped in the oblique view; the plan view and the colour scale "
        "show their full height.",
        "Height provenance is drawn: a panel whose heights are mostly the "
        "deterministic fallback is flagged in the panel itself.",
        "3-D view, rendering only: matplotlib's 3D axes sort whole ARTISTS by "
        "depth and have no depth buffer, so a semi-transparent, subsampled "
        "ground surface appeared to pass through buildings. Corrected by "
        "drawing the terrain at full grid resolution and fully opaque, "
        "disabling computed z-order and stating it explicitly (ground behind, "
        "buildings in front, which is what a camera above the terrain sees), "
        "giving boxes a thin edge, and starting each box at the LOWEST REAL "
        "TERRAIN under its own footprint rather than at the single "
        "bounding-box-centroid sample that `Building.ground_height` stores. "
        "Roofs, heights, colours and terrain values are untouched; only a "
        "box's hidden lower extent changed, plus a documented %.2f m sink that "
        "prevents coplanar z-fighting. Applied identically to all six panels."
        % GROUND_SINK_M,
        "Measured before the fix: because `ground_height` is one centroid "
        "sample, the real terrain rises above the drawn base somewhere under "
        "EVERY building of all six panels -- by 0.01 to 3.35 m in five cities "
        "and up to 11.43 m in Chongqing. Exactly one building, in Chongqing, "
        "has terrain above its ROOF. That is a property of the single-point "
        "ground convention in the frozen importer, not of this figure, and no "
        "data was changed to hide it.",
    ]
    render_params = dict(RENDER["figure_a"])
    render_params.update({
        "selection_rule_id": "D",
        "selected_subareas": dict(FIGURE_A_SUBAREAS),
        "measured_height_floor": FIGURE_A_MEASURED_FLOOR,
        "representativeness_axes": list(FIGURE_A_AXES),
        "height_norm": "LogNorm(vmin=%.1f, vmax=%.1f)" % (HEIGHT_VMIN,
                                                          HEIGHT_VMAX),
        "hillshade_azimuth_deg": 315.0, "hillshade_altitude_deg": 45.0,
        "three_d_vertical_span_m": span,
        "three_d_terrain_alpha": 1.0,
        "three_d_building_alpha": 1.0,
        "three_d_terrain_stride": 1,
        "three_d_computed_zorder": False,
        "three_d_zorder_terrain": 0,
        "three_d_zorder_buildings": 2,
        "three_d_building_base": "lowest real terrain under the building's own "
                                 "footprint",
        "three_d_ground_sink_m": GROUND_SINK_M,
        "figure_size_in": [7.2, 5.3],
    })

    caches = {data["city"]: data["caches"] for data in cities}
    written = []
    produced = [
        (stem_plan, files_plan,
         "Six-city real-geospatial overview, plan view: hill-shaded "
         "bare-earth terrain with the rasterised building-height field, "
         "one representative registered subarea per city."),
        (stem_3d, files_3d,
         "Six-city real-geospatial overview, oblique view: the same "
         "representative registered subareas under an identical vertical "
         "span."),
    ]
    for stem, files, purpose in [row for row in produced if row[0] is not None]:
        path = sidecar.write(
            stem, purpose=purpose,
            classification=sidecar.ENVIRONMENT_RENDER,
            files=files, cities=list(FIGURE_A_CITIES), scenarios=scenarios,
            source_caches=caches, allocator=None,
            planner={"used": False,
                     "why": "an environment render plans nothing"},
            path_geometry_replayed=False, summary_consistency=None,
            selection_rule=FIGURE_A_RULE, render_parameters=render_params,
            notes=notes)
        written.append({"stem": stem.name, "files": files,
                        "sidecar": path.name})

    return {"figures": written, "scenarios": scenarios}


if __name__ == "__main__":  # pragma: no cover - operator entry point
    import sys
    picked = tuple(sys.argv[1:]) or ("plan", "3d")
    print(json.dumps(render(variants=picked), indent=1, default=str))
