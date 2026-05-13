# Visual Style Guide — Bachelor's Thesis
# "Analyse traditioneller und lernbasierter Ähnlichkeitsmaße für 3D Punktwolken"

---

## 0. Philosophy

All figures follow a consistent visual language so the reader never has to re-learn what a color, a label, or a column position means.
The four governing rules are:

1. **Semantic color constancy** — each metric and each model always uses the same color, across every chart type.
2. **Minimal chrome** — no decorative borders, no colored backgrounds, no gradient fills on bars; only the data should draw the eye.
3. **Print-safe** — all line series are also distinguishable by line style (solid / dashed / dotted) so the figure survives black-and-white printing.
4. **Naming and ordering constancy** — every figure uses the canonical short label for each metric (CD, EMD, HD, APML) and each model (PointNet++, DGCNN, PointNeXt) and the canonical column / row order defined in Section 3.0. Mixed labels such as "PointNet2" or the long form "Hausdorff" beside short forms are not allowed.

---

## 1. Figure Sizes & Output

| Figure type                          | Size (inches) | Aspect |
|--------------------------------------|---------------|--------|
| Standard line / bar chart            | 10 × 6        | 5:3    |
| Wide comparison chart (≥ 4 groups)   | 12 × 6        | 2:1    |
| Square illustration (2D metric)      | 7 × 7         | 1:1    |
| Similarity / distance matrix         | 10 × 8.5      | ~1.18  |
| Distribution / KDE plot              | 10 × 6        | 5:3    |
| Trade-off scatter                    | 10 × 7        | ~1.43  |
| Dual-axis stability chart            | 10 × 6        | 5:3    |

**DPI**: always save at `300` dpi (PDF/PNG for LaTeX inclusion).  
**Format**: prefer `PDF` for vector graphics (line charts, bar charts, illustrations).
Use `PNG` at 300 dpi only when the figure contains rasterized data (e.g., 3D renders).

---

## 2. Typography

| Element          | Size (pt) | Weight   | Notes                              |
|------------------|-----------|----------|------------------------------------|
| Figure title     | 14        | regular  | Used only outside LaTeX; omit title when figure has a `\caption` |
| Axis label       | 13        | regular  |                                    |
| Tick label       | 11        | regular  |                                    |
| Legend text      | 11        | regular  |                                    |
| Annotation text  | 10        | regular  | In-figure labels, callouts         |

**Font family**: `"DejaVu Sans"` (matplotlib default).
If a custom font is desired for consistency with the LaTeX body font, set `font.family: sans-serif` and `font.sans-serif: ["Helvetica Neue", "Arial", "DejaVu Sans"]` — but only if the font is installed.

---

## 3. Color Palette

### 3.0 Naming Conventions & Canonical Orderings

Before any plot is drawn, every metric and model name read from a CSV, a `results` dict or an experiment log must be passed through `canonical_metric_label()` / `canonical_model_label()` (see `thesis_style.py`).
This guarantees a single label per concept across the whole thesis.

**Canonical labels**

| Concept              | Allowed label   | Aliases that must be rewritten            |
|----------------------|-----------------|-------------------------------------------|
| Chamfer Distance     | `CD`            | `Chamfer`, `Chamfer Distance`             |
| Earth Mover's Dist.  | `EMD`           | `Earth Mover's Distance`, `EarthMover`    |
| Hausdorff Distance   | `HD`            | `Hausdorff`, `Hausdorff Distance`         |
| APML                 | `APML`          | —                                         |
| PointNet++           | `PointNet++`    | `PointNet2`, `PointNetPP`, `pointnet2`    |
| DGCNN                | `DGCNN`         | `dgcnn`                                   |
| PointNeXt            | `PointNeXt`     | `PointNext`, `pointnext`                  |

The short forms `CD / EMD / HD / APML` are mandatory on axis tick labels, legend entries and colorbar labels.
Use the long form (e.g. "Chamfer Distance (CD)") only in figure captions and body text on first mention.

**Canonical orderings** (from `thesis_style.py`)

```
METRIC_ORDER = ["CD", "EMD", "HD", "APML"]
MODEL_ORDER  = ["PointNet++", "DGCNN", "PointNeXt"]
METHOD_ORDER = MODEL_ORDER + METRIC_ORDER     # for axes that mix both
```

When a heatmap or grouped bar chart shows models *and* metrics on the same axis, place the models first (in `MODEL_ORDER`) and the metrics afterwards (in `METRIC_ORDER`).
This keeps the boundary between learned and classical methods at the same visual position in every figure.
If a figure uses a different order (e.g. sorted by mean mAP), state the criterion explicitly in the LaTeX `\caption{}`.

**ShapeNet category order** for per-category plots is defined by `CATEGORY_ORDER` in `thesis_style.py` and groups categories by semantic family (furniture → vehicles → tools → other) so that visual patterns across rows remain coherent.
A different order — typically sorted by row-mean — is permitted for a single figure if it makes a particular pattern legible, but the choice must be documented in the caption.

---

### 3.1 Semantic metric colors
These colors are fixed. Whenever a plot shows multiple metrics together, each metric always uses its assigned color.

| Metric                         | Color name        | Hex       | RGB              |
|--------------------------------|-------------------|-----------|------------------|
| Chamfer Distance (CD)          | Coral Red         | `#D64040` | (214,  64,  64)  |
| Earth Mover's Distance (EMD)   | Steel Blue        | `#4A7FC1` | ( 74, 127, 193)  |
| Hausdorff Distance (HD)        | Amber             | `#D4882A` | (212, 136,  42)  |
| APML                           | Sage Green        | `#4E9E6B` | ( 78, 158, 107)  |

### 3.2 Semantic model colors
These colors are fixed for learned models.

| Model         | Color name         | Hex       | RGB              |
|---------------|--------------------|-----------|------------------|
| PointNet++    | Medium Purple      | `#7B4F9E` | (123,  79, 158)  |
| DGCNN         | Dark Teal          | `#2A9486` | ( 42, 148, 134)  |
| PointNeXt     | Deep Orange        | `#D46B2A` | (212, 107,  42)  |

### 3.3 ShapeNet category colors
Used in multi-class distribution plots, per-category bar charts, and KDE plots.
These deliberately match the matplotlib default cycle so legacy plots stay consistent.

| Category     | Hex       | Matplotlib cycle index |
|--------------|-----------|------------------------|
| Chairs       | `#1f77b4` | C0 — blue              |
| Tables       | `#ff7f0e` | C1 — orange            |
| Airplanes    | `#2ca02c` | C2 — green             |
| Buses        | `#d62728` | C3 — red               |
| Motorcycles  | `#9467bd` | C4 — purple            |
| Lamps        | `#8c564b` | C5 — brown             |
| Sofas        | `#e377c2` | C6 — pink              |
| Rifles       | `#7f7f7f` | C7 — gray              |

### 3.4 Point cloud illustration colors (2D diagrams)
Used in all schematic figures showing two point sets P and Q.

| Role                | Hex       | Notes                              |
|---------------------|-----------|------------------------------------|
| Point cloud P (red) | `#D63030` | Source / reference cloud           |
| Point cloud Q (blue)| `#2B5CE6` | Target / query cloud               |

### 3.5 Sequential palette for parameter sweeps
When plotting a single metric across multiple discrete parameter values (e.g., N_Target or oversampling ratio), use the `plasma` colormap sampled at evenly-spaced intervals.
Avoid using `viridis` for line series (reserve it for heatmaps) so the two uses stay visually distinct.

Example for 4 values:
```python
import matplotlib.pyplot as plt
import numpy as np
cmap = plt.get_cmap("plasma")
colors = [cmap(v) for v in np.linspace(0.1, 0.85, 4)]
```

---

## 4. Background & Grid

```
Figure background:  white   (#FFFFFF)
Axes background:    white   (#FFFFFF)
Grid color:         #E0E0E0
Grid line width:    0.8 pt
Grid alpha:         0.8
Grid axis:          both (major only)
Grid line style:    solid
Spine color:        #CCCCCC  (all four spines visible, but thin)
Spine line width:   0.8 pt
```

No colored axis backgrounds. No figure-level background color.

---

## 5. Line Charts

| Property                  | Value                |
|---------------------------|----------------------|
| Line width (main series)  | 2.0 pt               |
| Marker size               | 7 pt                 |
| Marker edge width         | 0 (no edge)          |
| Confidence band alpha     | 0.20                 |
| Confidence band edge      | none (no border)     |

**Line + marker style assignments** (use these when multiple series appear on one plot):

| Series index | Line style | Marker |
|--------------|------------|--------|
| 1st          | solid      | `o` (circle)    |
| 2nd          | dashed     | `s` (square)    |
| 3rd          | dotted     | `D` (diamond)   |
| 4th          | dash-dot   | `^` (triangle)  |

Color is assigned by semantic role (metric or model) from Section 3, overriding the index ordering above.

**Dual-axis charts**: left y-axis label and tick marks in the color of the left-axis series; right y-axis label and tick marks in the color of the right-axis series. Both axes share the same white background.

---

## 6. Bar Charts

| Property              | Value                          |
|-----------------------|--------------------------------|
| Bar width             | 0.65 (single group), adjust for grouped |
| Bar edge color        | same as fill, 10 % darker      |
| Bar edge line width   | 0.5 pt                         |
| Error bar color       | `#404040`                      |
| Error bar cap size    | 4 pt                           |
| Error bar line width  | 1.2 pt                         |
| Bar alpha             | 1.0 (no transparency)          |

For **grouped bar charts** comparing multiple metrics or models, assign bar colors from the semantic palette (Section 3.1 / 3.2). Never use matplotlib's default cycle for bars — always explicitly set color per semantic role.

**Hatching** (for print safety): if a chart has ≥ 4 groups, add a light hatch pattern so bars remain distinguishable in grayscale:

| Group index | Hatch    |
|-------------|----------|
| 1st         | (none)   |
| 2nd         | `//`     |
| 3rd         | `\\`     |
| 4th         | `xx`     |
| 5th         | `..`     |

Set `hatch` linewidth via `mpl.rcParams["hatch.linewidth"] = 0.6`.

---

## 7. Heatmaps & Similarity/Distance Matrices

Two distinct colormaps are used depending on context:

| Use case                                          | Colormap         | Direction            |
|---------------------------------------------------|------------------|----------------------|
| Distance matrices (lower = more similar / better)| `viridis`        | low=dark, high=bright|
| Transport plan / assignment matrices (APML matrix)| `Blues`          | low=white, high=dark |
| Cosine similarity matrices (higher = more similar)| `viridis`        | low=dark, high=bright|

> **Note on consistency**: your existing retrieval heatmaps (Chamfer, PointNet++ cosine similarity) correctly use `viridis`. Your 2D APML assignment matrix uses `Blues`. This distinction is intentional — `Blues` is for doubly-stochastic assignment matrices where the semantics differ from pairwise distance matrices. Keep them separate.

**Common settings for all heatmaps:**
```
Colorbar label font size:  11 pt
Cell edge lines:           none (seaborn/imshow default)
Category separator lines:  white, linewidth 2.5 pt
Annotation in cells:       omit unless N ≤ 10 × 10; font size 9 pt, color auto (white on dark, black on light)
```

### 7.1 Mixed Model + Metric axes

Whenever a heatmap places learned **models** and classical **metrics** on the same axis (typical case: x-axis of a per-category mAP heatmap), the two groups must be visually separated:

- Order columns / rows as `MODEL_ORDER` followed by `METRIC_ORDER` (Section 3.0).
- Draw a thick white separator at the boundary using `add_group_separator(ax, position=len(MODEL_ORDER) - 0.5)` (`linewidth=2.5`, matching the category-separator spec).
- Add a secondary axis header with `add_axis_group_header(ax, [("Lernbasiert", 0, 2), ("Klassisch", 3, 6)])` so the reader sees at a glance which columns are learned and which are classical.
- The axis label must read `"Methode"` (or `"Method"`); avoid `"Model / Metric"`, which mixes the categories without distinguishing them.

### 7.2 Colorbar labels

The colorbar label is the metric **name only**, not its scope.
Use `mAP`, not `Overall mAP` or `Per-Category mAP` — the scope belongs in the LaTeX `\caption{}`.
The same rule applies to other scalar quantities (`Recall@10`, not `Mean Recall@10 across categories`; `Cosine similarity`, not `Average cosine similarity`).

### 7.3 Shared color scale across related heatmaps

If two or more heatmaps will be referenced in the same paragraph or appear side by side (e.g. an "Overall" heatmap and a "Per-Category" heatmap of the same quantity), share `vmin` and `vmax` so that identical color = identical value.
Compute a common range over the union of values before plotting:

```python
vmin = min(df_overall.values.min(), df_per_cat.values.min())
vmax = max(df_overall.values.max(), df_per_cat.values.max())
ax.imshow(M, cmap=CMAPS["distance_matrix"], vmin=vmin, vmax=vmax)
```

If the value ranges are too different and a shared scale would flatten the contrast in one of the figures, retain individual scales but add an explicit note to both captions ("Note: color scale differs from Fig. X.Y").

### 7.4 Per-category heatmap row order

The default row order is `CATEGORY_ORDER` (`thesis_style.py`).
A row-mean sort is permitted for a single figure if it makes a particular pattern (easy classes vs. hard classes) more legible.
Either way, the choice must be stated in the caption.

---

## 8. Distribution / KDE Plots

| Property           | Value                          |
|--------------------|-------------------------------|
| Fill alpha         | 0.35                           |
| Line width         | 2.0 pt                         |
| Fill color         | same as line color             |
| x-axis label       | always "Distance" or the specific metric name |
| y-axis label       | "Density"                      |

Use category colors from Section 3.3 when the distributions represent ShapeNet classes.
Use metric colors from Section 3.1 when comparing the distribution of a property across metrics.

---

## 9. 2D Metric Illustration Figures (Schematic Diagrams)

These are the borderless, axis-free diagrams used to explain how each metric works.
All use the same point colors (Section 3.4: red = P, blue = Q).

| Metric    | Connection line style             | Color / alpha              |
|-----------|-----------------------------------|----------------------------|
| Chamfer   | Dashed, lw=1.8                   | `#AAAAAA` (gray)            |
| EMD       | Solid, lw=2.0                    | `#404040` (dark charcoal)   |
| Hausdorff | Max-distance: solid, lw=3.0; radius arc: dashed, lw=1.5 | Max: `#5B2D8E` (dark purple); Arc: `#C8A8D0` alpha=0.7 |
| APML      | Solid, lw proportional to weight  | `#5B2D8E` to `#C8A8D0` (alpha = normalized weight) |

**Point marker settings:**
```
Marker style:   'o' (filled circle)
Marker size:    140 (plt.scatter s= units) or 12 pt (for plt.plot)
Edge width:     0
```

**Figure settings for illustrations:**
```
fig.patch.set_visible(False)   # transparent background
ax.axis('off')                 # no axes, no ticks, no border
tight_layout with pad=0.1
```

---

## 10. Scatter Plots

| Property              | Value                              |
|-----------------------|------------------------------------|
| Default marker size   | 50 (scatter s= units)              |
| Edge width            | 0.3 pt, color `#FFFFFF`            |
| Alpha                 | 0.75                               |
| Multiple series       | vary color (semantic palette) AND marker shape (see Section 5 table) |

For trade-off plots (e.g., Stability vs. Runtime), use `N_Target` as color (plasma sequential) and `k` ratio as marker shape, or vice versa — never encode both on color alone.

---

## 11. Log-Scale Axes

When using log scale:
- Always set `ax.xaxis.set_major_formatter(matplotlib.ticker.LogFormatterSciNotation())` **or** use plain integer tick labels when values are round (1, 10, 100, 1000 → use `[1e0, 1e1, 1e2, 1e3]` with integer labels `["1", "10", "100", "1000"]`).
- Grid lines: show **both** major and minor grid on log axes, minor grid at alpha=0.4.
- Axis label always states "(Log Scale)" in parentheses, e.g., `"Number of Points (Log Scale)"`.

---

## 12. Legend

| Property        | Value                        |
|-----------------|------------------------------|
| Location        | `"best"` (matplotlib auto)   |
| Frame           | visible, edge `#CCCCCC`, lw=0.8, rounded corners (`fancybox=False`) |
| Frame alpha     | 0.9                          |
| Font size       | 11 pt                        |
| Handle length   | 2.0 em                       |
| Column spacing  | 1.0 em                       |

Place the legend inside the axes when it does not overlap data. For dual-axis charts, combine both series into a single legend inside the axes (do not use two separate legends).

---

## 13. Matplotlib rcParams Snippet

Copy this block into every plotting script, or import from `thesis_style.py` (see below).

```python
import matplotlib as mpl
import matplotlib.pyplot as plt

def apply_thesis_style():
    mpl.rcParams.update({
        # Figure
        "figure.dpi":            150,   # screen preview
        "savefig.dpi":           300,   # saved output
        "figure.facecolor":      "white",
        "axes.facecolor":        "white",
        "figure.autolayout":     False,

        # Font
        "font.family":           "sans-serif",
        "font.sans-serif":       ["DejaVu Sans", "Arial", "Helvetica Neue"],
        "font.size":             11,
        "axes.titlesize":        14,
        "axes.labelsize":        13,
        "xtick.labelsize":       11,
        "ytick.labelsize":       11,
        "legend.fontsize":       11,

        # Grid
        "axes.grid":             True,
        "grid.color":            "#E0E0E0",
        "grid.linewidth":        0.8,
        "grid.alpha":            0.8,
        "grid.linestyle":        "-",

        # Spines
        "axes.spines.top":       False,
        "axes.spines.right":     False,
        "axes.edgecolor":        "#CCCCCC",
        "axes.linewidth":        0.8,

        # Ticks
        "xtick.direction":       "out",
        "ytick.direction":       "out",
        "xtick.major.size":      4,
        "ytick.major.size":      4,
        "xtick.color":           "#555555",
        "ytick.color":           "#555555",

        # Lines & markers
        "lines.linewidth":       2.0,
        "lines.markersize":      7,

        # Legend
        "legend.framealpha":     0.9,
        "legend.edgecolor":      "#CCCCCC",
        "legend.fancybox":       False,

        # Hatch
        "hatch.linewidth":       0.6,

        # Color cycle — metric colors first, then model colors
        "axes.prop_cycle": mpl.cycler(color=[
            "#D64040",  # CD        — Coral Red
            "#4A7FC1",  # EMD       — Steel Blue
            "#D4882A",  # HD        — Amber
            "#4E9E6B",  # APML      — Sage Green
            "#7B4F9E",  # PointNet++— Medium Purple
            "#2A9486",  # DGCNN     — Dark Teal
            "#D46B2A",  # PointNeXt — Deep Orange
        ]),
    })
```

---

## 14. thesis_style.py — Importable Module

The repository file `thesis_style.py` is the single source of truth — keep it in sync; the snippet below is a starting point.
In addition to the symbols shown here, the actual module also exports:

- `METRIC_ORDER`, `MODEL_ORDER`, `METHOD_ORDER`, `CATEGORY_ORDER` — canonical orderings (Section 3.0)
- `METRIC_ALIASES`, `MODEL_ALIASES`, `canonical_metric_label()`, `canonical_model_label()` — alias rewriting
- `add_group_separator()`, `add_axis_group_header()` — heatmap group separators (Section 7.1)
- `set_log_axis()`, `add_confidence_band()` — log-axis and CI helpers

Save this file as `thesis_style.py` in your project root and use `from thesis_style import *` at the top of every plotting script.

```python
"""
thesis_style.py
Central style configuration for all thesis figures.
Usage: from thesis_style import apply_thesis_style, COLORS, CMAPS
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
PC_RED  = "#D63030"   # Point cloud P (source)
PC_BLUE = "#2B5CE6"   # Point cloud Q (target)

# ── Colormaps ────────────────────────────────────────────────────────────────

CMAPS = {
    "distance_matrix":    "viridis",   # pairwise distance / similarity matrices
    "assignment_matrix":  "Blues",     # transport plan / assignment matrices
    "parameter_sweep":    "plasma",    # sequential: discrete parameter values
}

# ── Figure sizes (width, height) in inches ───────────────────────────────────

FIGSIZE = {
    "standard":     (10, 6),
    "wide":         (12, 6),
    "square_illus": (7,  7),
    "matrix":       (10, 8.5),
    "distribution": (10, 6),
    "scatter":      (10, 7),
}

# ── Line / marker style cycle ────────────────────────────────────────────────

LINE_STYLES  = ["-",  "--", ":",  "-."]
MARKER_STYLES = ["o", "s",  "D",  "^",  "v"]
HATCH_STYLES  = ["",  "//", "\\", "xx", ".."]

# ── Apply global rcParams ────────────────────────────────────────────────────

def apply_thesis_style():
    """Call once at the top of each script before any plt calls."""
    mpl.rcParams.update({
        "figure.dpi":          150,
        "savefig.dpi":         300,
        "savefig.bbox":        "tight",
        "savefig.pad_inches":  0.05,
        "figure.facecolor":    "white",
        "axes.facecolor":      "white",
        "figure.autolayout":   False,

        "font.family":         "sans-serif",
        "font.sans-serif":     ["DejaVu Sans", "Arial", "Helvetica Neue"],
        "font.size":           11,
        "axes.titlesize":      14,
        "axes.labelsize":      13,
        "xtick.labelsize":     11,
        "ytick.labelsize":     11,
        "legend.fontsize":     11,

        "axes.grid":           True,
        "grid.color":          "#E0E0E0",
        "grid.linewidth":      0.8,
        "grid.alpha":          0.8,
        "grid.linestyle":      "-",

        "axes.spines.top":     False,
        "axes.spines.right":   False,
        "axes.edgecolor":      "#CCCCCC",
        "axes.linewidth":      0.8,

        "xtick.direction":     "out",
        "ytick.direction":     "out",
        "xtick.major.size":    4,
        "ytick.major.size":    4,
        "xtick.color":         "#555555",
        "ytick.color":         "#555555",

        "lines.linewidth":     2.0,
        "lines.markersize":    7,

        "legend.framealpha":   0.9,
        "legend.edgecolor":    "#CCCCCC",
        "legend.fancybox":     False,

        "hatch.linewidth":     0.6,

        "axes.prop_cycle": mpl.cycler(color=[
            "#D64040", "#4A7FC1", "#D4882A", "#4E9E6B",
            "#7B4F9E", "#2A9486", "#D46B2A",
        ]),
    })


# ── Helper: sequential colors for parameter sweep ────────────────────────────

def sweep_colors(n: int, cmap_name: str = "plasma",
                 vmin: float = 0.1, vmax: float = 0.85):
    """Return n evenly spaced colors from a sequential colormap."""
    cmap = plt.get_cmap(cmap_name)
    return [cmap(v) for v in np.linspace(vmin, vmax, n)]


# ── Helper: save figure in thesis quality ───────────────────────────────────

def save_figure(fig, path: str, fmt: str = "pdf"):
    """Save figure at 300 dpi with tight bounding box."""
    fig.savefig(f"{path}.{fmt}", dpi=300, bbox_inches="tight",
                pad_inches=0.05, format=fmt)
    print(f"Saved: {path}.{fmt}")


# ── Helper: illustration figure (no axes) ────────────────────────────────────

def make_illustration_fig():
    """Return (fig, ax) configured for a 2D metric illustration."""
    fig, ax = plt.subplots(figsize=FIGSIZE["square_illus"])
    fig.patch.set_alpha(0)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax
```

---

## 15. Quick-Reference Card

```
METRIC COLORS          MODEL COLORS           CATEGORY COLORS
CD       #D64040 ●     PointNet++ #7B4F9E ●   Chairs      #1f77b4 ●
EMD      #4A7FC1 ●     DGCNN      #2A9486 ●   Tables      #ff7f0e ●
HD       #D4882A ●     PointNeXt  #D46B2A ●   Airplanes   #2ca02c ●
APML     #4E9E6B ●                            Buses       #d62728 ●
                                               Motorcycles #9467bd ●

CANONICAL ORDERS (use on every axis, legend, table)
METRIC_ORDER  =  CD,  EMD, HD, APML
MODEL_ORDER   =  PointNet++, DGCNN, PointNeXt
METHOD_ORDER  =  MODEL_ORDER ++ METRIC_ORDER       (mixed axes)
CATEGORY_ORDER (default) = Chair, Sofa, Table, Bench, Airplane, Car,
                            Watercraft, Rifle, Guitar, Lamp

CANONICAL LABELS — never write "PointNet2" or "Hausdorff" on an axis
CD  EMD  HD  APML
PointNet++   DGCNN   PointNeXt

POINT CLOUD ILLUSTRATIONS
P (source) = #D63030 (red)     Q (target) = #2B5CE6 (blue)

CONNECTION LINES
Chamfer:   gray dashed   #AAAAAA   lw=1.8
EMD:       charcoal solid #404040  lw=2.0
Hausdorff: dark purple   #5B2D8E  lw=3.0  + arc: #C8A8D0 dashed lw=1.5
APML:      purple alpha  #5B2D8E→#C8A8D0, alpha ∝ weight

COLORMAPS
Distance/similarity matrices  →  viridis
Assignment/transport matrices →  Blues
Parameter sweeps (lines)      →  plasma  [0.1 – 0.85]

HEATMAPS
Mixed Model + Metric axis     →  add_group_separator at position N_models - 0.5
                                 + add_axis_group_header(["Lernbasiert", "Klassisch"])
Colorbar label                →  metric name only ("mAP", not "Overall mAP")
Side-by-side comparison       →  share vmin/vmax over the union of values

FIGURE OUTPUT
DPI = 300, format = PDF (line art) / PNG (raster), bbox = tight
```

---

## 16. Checklist Before Exporting a Figure

- [ ] `apply_thesis_style()` called at the top of the script
- [ ] Every color assigned from the semantic palette (no random matplotlib defaults for metrics/models)
- [ ] All metric / model strings passed through `canonical_metric_label()` / `canonical_model_label()` — no `PointNet2`, `Hausdorff`, `Chamfer Distance` on any axis or legend
- [ ] Columns / rows ordered by `MODEL_ORDER`, `METRIC_ORDER`, `METHOD_ORDER` or `CATEGORY_ORDER` (deviations documented in the caption)
- [ ] Heatmaps that mix Models and Metrics on one axis use `add_group_separator()` and `add_axis_group_header()`; axis label says `"Methode"`, not `"Model / Metric"`
- [ ] Colorbar label is the metric name only (e.g. `mAP`, not `Overall mAP`)
- [ ] Heatmaps that will be compared side by side share `vmin`/`vmax`, or the difference is noted in both captions
- [ ] **NO TITLE** on the figure (titles go in LaTeX `\caption{}` instead)
- [ ] Log-scale axes labeled with "(Log Scale)"
- [ ] Confidence bands use `alpha=0.20`
- [ ] Legend inside the axes, no duplicate entries
- [ ] Top and right spines removed (handled by rcParams, but verify)
- [ ] **Saved as PDF (vector)** via `save_figure()` at 300 dpi, unless figure contains rasterized data
- [ ] File name follows convention: `exp<NN>_<short_description>.<pdf|png>`