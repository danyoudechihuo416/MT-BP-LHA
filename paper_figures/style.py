"""
paper_figures/style.py
----------------------
One publication style for every spatial figure.

Journal-facing rules enforced here rather than per figure: no baked-in "Figure X"
caption, no suptitle, modest font sizes that stay readable at single-column
width, and vector output by default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

BASE_PT = 8.0

RC: dict[str, Any] = {
    "font.family": "DejaVu Sans",
    "font.size": BASE_PT,
    "axes.titlesize": BASE_PT + 0.5,
    "axes.labelsize": BASE_PT,
    "xtick.labelsize": BASE_PT - 1.0,
    "ytick.labelsize": BASE_PT - 1.0,
    "legend.fontsize": BASE_PT - 1.0,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "0.7",
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.1,
    "patch.linewidth": 0.4,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,      # embed TrueType, not Type 3 -- most journals require it
    "ps.fonttype": 42,
    "svg.fonttype": "none",  # keep text as text in SVG so it stays editable
    "figure.dpi": 120,
}

PNG_DPI = 400
FORMATS = ("pdf", "svg", "png")

#: Qualitative sequence for UAVs. Colour is never the only channel -- every
#: consumer of this list also varies line style and marker.
UAV_COLOURS = ("#1b6ca8", "#c1462f", "#2e7d32", "#7b4ea3",
               "#b8860b", "#0f7d80", "#8c564b", "#d16ba5")
UAV_LINESTYLES = ("-", "--", "-.", (0, (4, 1, 1, 1)),
                  (0, (5, 2)), (0, (1, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (6, 2, 1, 2)))
UAV_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


def use_style() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC)


def panel_label(ax: Any, text: str, *, x: float = 0.01, y: float = 0.99,
                three_d: bool = False) -> None:
    """A bare `(a)` in the panel corner -- never a baked-in figure caption."""
    kwargs = dict(transform=ax.transAxes, fontsize=BASE_PT + 1.0,
                  fontweight="bold", va="top", ha="left")
    if three_d:
        ax.text2D(x, y, text, **kwargs)
    else:
        ax.text(x, y, text, **kwargs)


def save_all(figure: Any, stem: Path) -> dict[str, str]:
    """Write pdf + svg + png and return {format: relative path}."""
    import matplotlib.pyplot as plt

    stem.parent.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for suffix in FORMATS:
        target = stem.with_suffix("." + suffix)
        if suffix == "png":
            figure.savefig(target, dpi=PNG_DPI)
        else:
            figure.savefig(target)
        written[suffix] = target.name
    plt.close(figure)
    return written


def scale_bar(ax: Any, length_m: float, *, x0: float, y0: float,
              label: str | None = None, colour: str = "black") -> None:
    """A plain metric scale bar in data coordinates."""
    ax.plot([x0, x0 + length_m], [y0, y0], color=colour, linewidth=1.8,
            solid_capstyle="butt", zorder=6)
    for edge in (x0, x0 + length_m):
        ax.plot([edge, edge], [y0 - length_m * 0.035, y0 + length_m * 0.035],
                color=colour, linewidth=1.8, zorder=6)
    ax.text(x0 + length_m / 2.0, y0 + length_m * 0.06,
            label or f"{length_m:g} m", ha="center", va="bottom",
            fontsize=BASE_PT - 1.0, color=colour, zorder=6)


def north_arrow(ax: Any, x: float, y: float, size_m: float,
                colour: str = "black") -> None:
    """North points along +y: the grid is the city's own UTM northing."""
    ax.annotate("", xy=(x, y + size_m), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=1.1),
                zorder=6)
    ax.text(x, y + size_m * 1.08, "N", ha="center", va="bottom",
            fontsize=BASE_PT - 1.0, color=colour, zorder=6)
