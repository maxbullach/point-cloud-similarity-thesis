# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
thesis_style.py
Central style configuration for all thesis figures.

KEY POLICIES
  * Always export to PDF (vector) unless the figure contains rasterised data.
  * Omit figure titles by default; the LaTeX \\caption{} is the figure label.
  * Call apply_thesis_style() once before any plt calls.
  * On every axis / legend, run model + metric strings through
    canonical_model_label() / canonical_metric_label() and order them
    according to MODEL_ORDER / METRIC_ORDER (see Section 3.0 of style_guide.md).
  * On heatmaps that mix Models and Metrics on the same axis, draw a thick
    white separator with add_group_separator() and add a secondary header
    via add_axis_group_header().

Usage:
    from thesis_style import (
        apply_thesis_style,
        METRIC_COLORS, MODEL_COLORS, CATEGORY_COLORS,
        METRIC_ORDER, MODEL_ORDER, METHOD_ORDER, CATEGORY_ORDER,
        canonical_metric_label, canonical_model_label,
        FIGSIZE, CMAPS,
        sweep_colors, save_figure, make_illustration_fig,
        set_log_axis, add_confidence_band,
        add_group_separator, add_axis_group_header,
    )
    apply_thesis_style()   # call once before any plt calls
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ── Semantic color dictionaries ─────────────────────────────────────────────

METRIC_COLORS = {
    "CD":   "#D64040",   # Chamfer Distance     — Coral Red
    "EMD":  "#4A7FC1",   # Earth Mover's Dist.  — Steel Blue
    "HD":   "#D4882A",   # Hausdorff Distance   — Amber
    "APML": "#4E9E6B",   # APML                 — Sage Green
}

MODEL_COLORS = {
    "PointNet++": "#7B4F9E",   # Medium Purple
    "DGCNN":      "#2A9486",   # Dark Teal
    "PointNeXt":  "#D46B2A",   # Deep Orange
}

CATEGORY_COLORS = {
    "Chairs":      "#1f77b4",
    "Tables":      "#ff7f0e",
    "Airplanes":   "#2ca02c",
    "Buses":       "#d62728",
    "Motorcycles": "#9467bd",
    "Lamps":       "#8c564b",
    "Sofas":       "#e377c2",
    "Rifles":      "#7f7f7f",
}

# Point cloud illustration colors
PC_RED  = "#D63030"   # Point cloud P (source / reference)
PC_BLUE = "#2B5CE6"   # Point cloud Q (target / query)

# ── Canonical naming & orderings ────────────────────────────────────────────
#
# RULE: every figure that shows metrics or models on an axis / in a legend
# MUST use the labels in METRIC_LABELS / MODEL_LABELS and the orders in
# METRIC_ORDER / MODEL_ORDER. Run any user-facing string through
# canonical_metric_label() / canonical_model_label() before plotting to
# absorb legacy aliases like "PointNet2" or "Hausdorff".

METRIC_ORDER = ["CD", "EMD", "HD", "APML"]                 # canonical column order for metrics
MODEL_ORDER  = ["PointNet++", "DGCNN", "PointNeXt"]        # canonical column order for learned models
METHOD_ORDER = MODEL_ORDER + METRIC_ORDER                  # mixed model-then-metric axis order

METRIC_LABELS = {                                          # short forms — use on every axis / legend
    "CD":   "CD",
    "EMD":  "EMD",
    "HD":   "HD",
    "APML": "APML",
}

MODEL_LABELS = {                                           # canonical model labels for axes / legends
    "PointNet++": "PointNet++",
    "DGCNN":      "DGCNN",
    "PointNeXt":  "PointNeXt",
}

# Aliases → canonical key. Extend as needed when legacy result CSVs surface.
METRIC_ALIASES = {
    "CD": "CD", "Chamfer": "CD", "Chamfer Distance": "CD", "ChamferDistance": "CD",
    "EMD": "EMD", "Earth Mover's Distance": "EMD", "EarthMover": "EMD",
    "HD": "HD", "Hausdorff": "HD", "Hausdorff Distance": "HD", "HausdorffDistance": "HD",
    "APML": "APML",
}
MODEL_ALIASES = {
    "PointNet++": "PointNet++", "PointNet2": "PointNet++", "PointNetPP": "PointNet++",
    "PointNet_pp": "PointNet++", "pointnet2": "PointNet++",
    "DGCNN": "DGCNN", "dgcnn": "DGCNN",
    "PointNeXt": "PointNeXt", "PointNext": "PointNeXt", "pointnext": "PointNeXt",
}

# Default category order for ShapeNet per-category heatmaps. Categories are
# grouped by semantic family (furniture → vehicles → tools → other) so that
# patterns across rows remain visually coherent. Override on a per-figure
# basis if the data requires it (e.g. sort by row-mean), but document the
# choice in the LaTeX caption.
CATEGORY_ORDER = [
    "Chair", "Sofa", "Table", "Bench",          # furniture
    "Airplane", "Car", "Watercraft",            # vehicles
    "Rifle", "Guitar",                          # tools / instruments
    "Lamp",                                     # other
]


def canonical_metric_label(name: str) -> str:
    """Return the canonical short label (CD / EMD / HD / APML) for a metric name."""
    return METRIC_ALIASES.get(name, name)


def canonical_model_label(name: str) -> str:
    """Return the canonical model label (PointNet++ / DGCNN / PointNeXt)."""
    return MODEL_ALIASES.get(name, name)

# 2D illustration connection line specs per metric
ILLUSTRATION_LINES = {
    "CD": {
        "color":     "#AAAAAA",
        "linestyle": "--",
        "linewidth": 1.8,
        "alpha":     1.0,
    },
    "EMD": {
        "color":     "#404040",
        "linestyle": "-",
        "linewidth": 2.0,
        "alpha":     1.0,
    },
    "HD_max": {
        "color":     "#5B2D8E",
        "linestyle": "-",
        "linewidth": 3.0,
        "alpha":     1.0,
    },
    "HD_arc": {
        "color":     "#C8A8D0",
        "linestyle": "--",
        "linewidth": 1.5,
        "alpha":     0.8,
    },
    # For APML: color and alpha are computed per-edge from normalized weight
    "APML_strong": "#5B2D8E",   # high-weight edge color
    "APML_weak":   "#C8A8D0",   # low-weight edge color
    "APML_lw_max": 2.5,
    "APML_lw_min": 0.5,
}

# ── Colormaps ────────────────────────────────────────────────────────────────

CMAPS = {
    "distance_matrix":   "viridis",  # pairwise distance or similarity matrices
    "assignment_matrix": "Blues",    # transport plan / APML assignment matrices
    "parameter_sweep":   "plasma",   # sequential: discrete parameter values on lines
}

# ── Figure sizes (width, height) in inches ───────────────────────────────────

FIGSIZE = {
    "standard":     (10, 6),     # standard line or bar chart
    "wide":         (12, 6),     # wide comparison chart (>= 4 groups)
    "square_illus": (7,  7),     # 2D metric illustration (no axes)
    "matrix":       (10, 8.5),   # similarity / distance matrix heatmap
    "distribution": (10, 6),     # KDE / distribution overlay
    "scatter":      (10, 7),     # trade-off scatter plot
}

# ── Line / marker / hatch style cycles ───────────────────────────────────────

LINE_STYLES   = ["-",  "--", ":",  "-."]
MARKER_STYLES = ["o",  "s",  "D",  "^",  "v"]
HATCH_STYLES  = ["",   "//", "\\", "xx", ".."]

# ── Apply global rcParams ────────────────────────────────────────────────────

def apply_thesis_style() -> None:
    """
    Apply global matplotlib rcParams for thesis figures.
    Call once at the top of each plotting script, before any plt calls.
    """
    mpl.rcParams.update({
        # Output quality
        "figure.dpi":          150,    # interactive / preview DPI
        "savefig.dpi":         300,    # export DPI
        "savefig.bbox":        "tight",
        "savefig.pad_inches":  0.05,

        # Background
        "figure.facecolor":    "white",
        "axes.facecolor":      "white",
        "figure.autolayout":   False,

        # Typography
        "font.family":         "sans-serif",
        "font.sans-serif":     ["DejaVu Sans", "Arial", "Helvetica Neue"],
        "font.size":           11,
        "axes.titlesize":      14,
        "axes.titleweight":    "normal",
        "axes.labelsize":      13,
        "xtick.labelsize":     11,
        "ytick.labelsize":     11,
        "legend.fontsize":     11,

        # Grid
        "axes.grid":           True,
        "grid.color":          "#E0E0E0",
        "grid.linewidth":      0.8,
        "grid.alpha":          0.8,
        "grid.linestyle":      "-",

        # Spines
        "axes.spines.top":     False,
        "axes.spines.right":   False,
        "axes.edgecolor":      "#CCCCCC",
        "axes.linewidth":      0.8,

        # Ticks
        "xtick.direction":     "out",
        "ytick.direction":     "out",
        "xtick.major.size":    4,
        "ytick.major.size":    4,
        "xtick.minor.size":    2,
        "ytick.minor.size":    2,
        "xtick.color":         "#555555",
        "ytick.color":         "#555555",

        # Lines & markers
        "lines.linewidth":     2.0,
        "lines.markersize":    7,
        "lines.markeredgewidth": 0.0,

        # Legend
        "legend.framealpha":   0.9,
        "legend.edgecolor":    "#CCCCCC",
        "legend.fancybox":     False,
        "legend.handlelength": 2.0,
        "legend.columnspacing": 1.0,

        # Hatching
        "hatch.linewidth":     0.6,

        # Default color cycle: metric colors first, then model colors
        "axes.prop_cycle": mpl.cycler(color=[
            "#D64040",   # CD        — Coral Red
            "#4A7FC1",   # EMD       — Steel Blue
            "#D4882A",   # HD        — Amber
            "#4E9E6B",   # APML      — Sage Green
            "#7B4F9E",   # PointNet++— Medium Purple
            "#2A9486",   # DGCNN     — Dark Teal
            "#D46B2A",   # PointNeXt — Deep Orange
        ]),
    })


# ── Helper: sequential colors for parameter sweep ────────────────────────────

def sweep_colors(
    n: int,
    cmap_name: str = "plasma",
    vmin: float = 0.10,
    vmax: float = 0.85,
):
    """
    Return n evenly-spaced colors from a sequential colormap.

    Parameters
    ----------
    n        : number of colors needed
    cmap_name: colormap name (default 'plasma' for parameter sweeps)
    vmin/vmax: range within the colormap [0, 1]

    Example
    -------
    colors = sweep_colors(4)   # for N_Target in [1024, 2048, 4096, 8192]
    """
    cmap = plt.get_cmap(cmap_name)
    return [cmap(v) for v in np.linspace(vmin, vmax, n)]


# ── Helper: save figure at thesis quality ────────────────────────────────────

def save_figure(fig, path: str, fmt: str = "pdf") -> None:
    """
    Save a figure at 300 dpi with tight bounding box.

    Parameters
    ----------
    fig  : matplotlib Figure object
    path : output path WITHOUT extension
    fmt  : 'pdf' (default, vector) or 'png' (raster)
    """
    full_path = f"{path}.{fmt}"
    fig.savefig(full_path, dpi=300, bbox_inches="tight",
                pad_inches=0.05, format=fmt)
    print(f"Saved: {full_path}")


# ── Helper: illustration figure (no axes, no border) ─────────────────────────

def make_illustration_fig():
    """
    Return (fig, ax) configured for a 2D metric illustration:
    square, no axes, transparent background.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE["square_illus"])
    fig.patch.set_alpha(0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


# ── Helper: configure log-scale axis ─────────────────────────────────────────

def set_log_axis(ax, which: str = "x") -> None:
    """
    Configure a log-scale axis with minor grid lines and clean tick labels.

    Parameters
    ----------
    ax    : matplotlib Axes
    which : 'x', 'y', or 'both'
    """
    import matplotlib.ticker as ticker

    axes = []
    if which in ("x", "both"):
        ax.set_xscale("log")
        axes.append(("x", ax.xaxis))
    if which in ("y", "both"):
        ax.set_yscale("log")
        axes.append(("y", ax.yaxis))

    for _, axis in axes:
        axis.set_minor_locator(ticker.LogLocator(subs="all", numticks=10))
        axis.set_minor_formatter(ticker.NullFormatter())

    ax.grid(True, which="minor", color="#EEEEEE", linewidth=0.5, alpha=0.6)
    ax.grid(True, which="major", color="#E0E0E0", linewidth=0.8, alpha=0.8)


# ── Helper: add confidence band ──────────────────────────────────────────────

def add_confidence_band(ax, x, y_mean, y_std, color, alpha: float = 0.20) -> None:
    """
    Add a shaded confidence band (mean ± std) to an existing axes.

    Parameters
    ----------
    ax     : matplotlib Axes
    x      : x-values (array-like)
    y_mean : mean y-values
    y_std  : standard deviation (or half-width of band)
    color  : band fill color (same as line color)
    alpha  : band transparency (default 0.20)
    """
    ax.fill_between(x, y_mean - y_std, y_mean + y_std,
                    color=color, alpha=alpha, linewidth=0)


# ── Helper: heatmap group separator ──────────────────────────────────────────

def add_group_separator(ax, position: float, orientation: str = "vertical",
                        color: str = "#FFFFFF", linewidth: float = 2.5) -> None:
    """
    Draw a thick white separator inside a heatmap to delimit semantic groups
    (e.g. between learned models and classical metrics on a shared axis).

    Use this whenever a heatmap mixes two conceptually different groups on
    the same axis (typical case: x-axis carrying both Models and Metrics).

    Parameters
    ----------
    ax          : matplotlib Axes containing the heatmap (imshow / pcolormesh)
    position    : data coordinate of the separator. For an imshow heatmap with
                  N columns indexed 0..N-1, use the boundary between the last
                  model column and the first metric column, e.g. 2.5 to
                  separate columns [0,1,2] from [3,4,5,6].
    orientation : "vertical" (between columns) or "horizontal" (between rows)
    color       : separator color (default white, matches cell separators)
    linewidth   : line width in points (default 2.5, matches Section 7 spec)
    """
    if orientation == "vertical":
        ax.axvline(x=position, color=color, linewidth=linewidth, zorder=10)
    elif orientation == "horizontal":
        ax.axhline(y=position, color=color, linewidth=linewidth, zorder=10)
    else:
        raise ValueError("orientation must be 'vertical' or 'horizontal'")


# ── Helper: secondary group header above an axis ─────────────────────────────

def add_axis_group_header(ax, groups, axis: str = "x",
                          pad_frac: float = 0.04, color: str = "#555555",
                          fontsize: int = 11) -> None:
    """
    Draw secondary group labels (e.g. "Lernbasiert" / "Klassisch") above the
    x-axis (or left of the y-axis) with a thin bracket spanning each group.

    Intended for mixed model+metric heatmaps; pair with add_group_separator.

    Parameters
    ----------
    ax      : matplotlib Axes
    groups  : list of (label, lo, hi) tuples in *cell-index units*. Inclusive
              indices, e.g. for a 7-column heatmap with 3 models and 4 metrics:
                  [("Lernbasiert", 0, 2), ("Klassisch", 3, 6)]
    axis    : "x" (header above the plot) or "y" (header left of the plot)
    pad_frac: distance from the axis in axes-fraction units (default 0.04)
    color   : bracket and label color
    fontsize: label font size (default 11 pt, matches axis-label spec)
    """
    if axis not in ("x", "y"):
        raise ValueError("axis must be 'x' or 'y'")

    for label, lo, hi in groups:
        mid = (lo + hi) / 2.0
        if axis == "x":
            y = 1.0 + pad_frac
            ax.annotate("",
                        xy=(lo - 0.4, y), xycoords=("data", "axes fraction"),
                        xytext=(hi + 0.4, y), textcoords=("data", "axes fraction"),
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
            ax.annotate(label,
                        xy=(mid, y + 0.025),
                        xycoords=("data", "axes fraction"),
                        ha="center", va="bottom",
                        fontsize=fontsize, color=color)
        else:  # axis == "y"
            x = -pad_frac
            ax.annotate("",
                        xy=(x, lo - 0.4), xycoords=("axes fraction", "data"),
                        xytext=(x, hi + 0.4), textcoords=("axes fraction", "data"),
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
            ax.annotate(label,
                        xy=(x - 0.02, mid),
                        xycoords=("axes fraction", "data"),
                        ha="right", va="center", rotation=90,
                        fontsize=fontsize, color=color)