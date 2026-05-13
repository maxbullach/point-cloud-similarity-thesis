# This file was written by Max Bullach with assistance from GitHub Copilot.

import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# ── Apply Thesis Style ───────────────────────────────────────────────────────
from thesis_style import apply_thesis_style, METRIC_COLORS, FIGSIZE, LINE_STYLES, MARKER_STYLES
apply_thesis_style()

# ── Load & filter ────────────────────────────────────────────────────────────
base = "results/37_cos"
df_a = pd.read_csv(f"{base}/retrieval_metrics_SetSemantic.csv")
df_b = pd.read_csv(f"{base}/retrieval_metrics_SetRandom.csv")

df_a = df_a[df_a["Category"] == "Overall"].copy()
df_b = df_b[df_b["Category"] == "Overall"].copy()

# Metric display order (roughly by performance, best first)
metric_order = ["PointNet", "CD", "APML", "Hausdorff", "EMD"]
df_a["Metric"] = pd.Categorical(df_a["Metric"], categories=metric_order, ordered=True)
df_b["Metric"] = pd.Categorical(df_b["Metric"], categories=metric_order, ordered=True)
df_a = df_a.sort_values("Metric")
df_b = df_b.sort_values("Metric")

# Map metric names to thesis style colors
metric_to_color = {
    "PointNet": "#7B4F9E",      # Model color: PointNet++
    "CD": METRIC_COLORS["CD"],  # Chamfer Distance
    "APML": METRIC_COLORS["APML"],  # APML
    "Hausdorff": METRIC_COLORS["HD"],  # Hausdorff
    "EMD": METRIC_COLORS["EMD"],  # Earth Mover's Distance
}
colors_list = [metric_to_color[m] for m in metric_order]

# ── Plot 1: Grouped bar chart – mAP comparison ──────────────────────────────
merged = pd.merge(
    df_a[["Metric", "mAP"]].rename(columns={"mAP": "Set COS (Curated)"}),
    df_b[["Metric", "mAP"]].rename(columns={"mAP": "Set Random"}),
    on="Metric",
)
merged = merged.set_index("Metric").loc[metric_order]

fig, ax = plt.subplots(figsize=FIGSIZE["standard"])
x = np.arange(len(metric_order))
width = 0.35
set_colors = ["#4A7FC1", "#D64040"]  # Steel Blue for Set COS, Coral Red for Random

bars_a = ax.bar(x - width / 2, merged["Set COS (Curated)"], width,
                label="Set COS (Curated)", color=set_colors[0], edgecolor=set_colors[0], linewidth=0.5)
bars_b = ax.bar(x + width / 2, merged["Set Random"], width,
                label="Set Random", color=set_colors[1], edgecolor=set_colors[1], linewidth=0.5)

ax.set_ylabel("mAP", fontsize=13)
ax.set_xlabel("Metric", fontsize=13)
ax.set_title("mAP Performance: Semantic-COS Curated vs. Random", fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(metric_order)
ax.set_ylim(0.50, 0.75)
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.05))
ax.legend(frameon=True)

# Value labels on bars
for bar_group in (bars_a, bars_b):
    for bar in bar_group:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

fig.tight_layout()
fig.savefig(f"{base}/mAP_comparison_bar_chart.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved mAP_comparison_bar_chart.png")

# ── Plot 2: Precision@k decay (Set COS) ─────────────────────────────────────
k_values = [1, 5, 10]

fig, ax = plt.subplots(figsize=FIGSIZE["standard"])
for i, metric in enumerate(metric_order):
    row = df_a[df_a["Metric"] == metric].iloc[0]
    precisions = [row["P@1"], row["P@5"], row["P@10"]]
    color = metric_to_color[metric]
    linestyle = LINE_STYLES[i % len(LINE_STYLES)]
    marker = MARKER_STYLES[i % len(MARKER_STYLES)]
    ax.plot(k_values, precisions,
            marker=marker, label=metric, color=color,
            linewidth=2.0, markersize=7, linestyle=linestyle)

ax.set_xlabel("$k$", fontsize=13)
ax.set_ylabel("Precision", fontsize=13)
ax.set_title("Precision@$k$ Decay (Semantic-COS Curated Set)", fontsize=14)
ax.set_xticks(k_values)
ax.set_xticklabels(k_values)
ax.xaxis.set_major_locator(ticker.FixedLocator(k_values))
ax.legend(frameon=True, fontsize=11)

fig.tight_layout()
fig.savefig(f"{base}/precision_decay_line_plot.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved precision_decay_line_plot.png")
