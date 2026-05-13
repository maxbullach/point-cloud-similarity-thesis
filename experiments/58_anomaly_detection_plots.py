# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 58: Aggregate and Visualize Anomaly Detection Results

Consumes Experiment 57 outputs and produces aggregation tables plus
publication-ready plots.

Inputs (default):
  - results/57/auroc_scores.csv
  - results/57/anomaly_scores.csv

Outputs (default: results/58):
  - aggregate_metrics.csv
  - auroc_matrix.csv
  - per_category_winners.csv
    - auroc_heatmap.pdf
    - macro_auroc_barchart.pdf
    - per_category_auroc_boxplot.pdf
    - roc_representative_categories.pdf
    - score_distributions_representative.pdf
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add project root to sys.path for thesis_style import
SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.thesis_style import (
    METRIC_COLORS, MODEL_COLORS, METHOD_ORDER,
    apply_thesis_style, save_figure,
    canonical_metric_label, canonical_model_label,
)


if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


DEFAULT_RESULTS_57 = PROJECT_ROOT / "results" / "57"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "58"


def _require_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {name}: {missing}")


def _read_inputs(results_57_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    auroc_path = results_57_dir / "auroc_scores.csv"
    scores_path = results_57_dir / "anomaly_scores.csv"

    if not auroc_path.exists():
        raise FileNotFoundError(f"Missing file: {auroc_path}")
    if not scores_path.exists():
        raise FileNotFoundError(f"Missing file: {scores_path}")

    auroc_df = pd.read_csv(auroc_path)
    scores_df = pd.read_csv(scores_path)

    _require_columns(auroc_df, ["Category", "Metric", "AUROC"], "auroc_scores.csv")
    _require_columns(scores_df, ["Category", "Metric", "File", "Label", "Score"], "anomaly_scores.csv")

    auroc_df["Category"] = auroc_df["Category"].astype(str)
    auroc_df["Metric"] = auroc_df["Metric"].astype(str)
    auroc_df["AUROC"] = pd.to_numeric(auroc_df["AUROC"], errors="coerce")

    scores_df["Category"] = scores_df["Category"].astype(str)
    scores_df["Metric"] = scores_df["Metric"].astype(str)
    scores_df["Label"] = pd.to_numeric(scores_df["Label"], errors="coerce")
    scores_df["Score"] = pd.to_numeric(scores_df["Score"], errors="coerce")

    auroc_df = auroc_df.dropna(subset=["AUROC"]).copy()
    scores_df = scores_df.dropna(subset=["Label", "Score"]).copy()
    scores_df["Label"] = scores_df["Label"].astype(np.int64)

    return auroc_df, scores_df


def build_auroc_matrix(auroc_df: pd.DataFrame) -> pd.DataFrame:
    matrix = auroc_df.pivot_table(index="Category", columns="Metric", values="AUROC", aggfunc="mean")

    # Canonical column order: learned models first, classical metrics second (style guide §3.0 / §7.1)
    ordered_cols = [c for c in METHOD_ORDER if c in matrix.columns]
    remaining = [c for c in matrix.columns if c not in ordered_cols]
    col_order = ordered_cols + remaining

    # Group rows by parent category (e.g. vase0..vase9 -> vase). Parent groups are
    # ordered by their group-mean (descending), then rows within each parent are
    # ordered by row-mean (descending).
    row_mean = matrix.mean(axis=1)

    def _parent_key(cat: str) -> str:
        m = re.match(r"^[A-Za-z]+", str(cat))
        return m.group(0).lower() if m else str(cat).lower()

    parent_means: dict[str, float] = {}
    for cat in matrix.index:
        parent = _parent_key(cat)
        parent_means.setdefault(parent, []).append(float(row_mean.loc[cat]))
    parent_means = {k: float(np.mean(v)) for k, v in parent_means.items()}

    cat_order = sorted(
        matrix.index.tolist(),
        key=lambda c: (
            -parent_means[_parent_key(c)],
            _parent_key(c),
            -float(row_mean.loc[c]),
            str(c).lower(),
        ),
    )
    matrix = matrix.loc[cat_order, col_order]
    return matrix


def build_aggregate_table(auroc_df: pd.DataFrame, scores_df: pd.DataFrame) -> pd.DataFrame:
    per_cat_counts = (
        scores_df.groupby(["Category", "Metric"], as_index=False)
        .size()
        .rename(columns={"size": "N_test"})
    )

    merged = auroc_df.merge(per_cat_counts, on=["Category", "Metric"], how="left")
    merged["N_test"] = merged["N_test"].fillna(0).astype(np.int64)

    rows: list[dict] = []
    for metric, g in merged.groupby("Metric", sort=False):
        values = g["AUROC"].to_numpy(dtype=np.float64)
        weights = g["N_test"].to_numpy(dtype=np.float64)

        macro_mean = float(np.mean(values)) if len(values) else float("nan")
        weighted_mean = float(np.average(values, weights=weights)) if weights.sum() > 0 else float("nan")

        rows.append(
            {
                "Metric": metric,
                "NumCategories": int(g["Category"].nunique()),
                "MacroMeanAUROC": macro_mean,
                "MacroMedianAUROC": float(np.median(values)) if len(values) else float("nan"),
                "MacroStdAUROC": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "MacroMinAUROC": float(np.min(values)) if len(values) else float("nan"),
                "MacroMaxAUROC": float(np.max(values)) if len(values) else float("nan"),
                "WeightedMeanAUROC": weighted_mean,
            }
        )

    out = pd.DataFrame(rows)
    out = out.sort_values(by=["MacroMeanAUROC", "WeightedMeanAUROC"], ascending=False).reset_index(drop=True)
    return out


def build_winner_table(auroc_df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    for category, g in auroc_df.groupby("Category", sort=False):
        best = float(g["AUROC"].max())
        winners = g[g["AUROC"] == best]["Metric"].tolist()
        share = 1.0 / max(len(winners), 1)
        for metric in winners:
            records.append(
                {
                    "Category": category,
                    "WinnerMetric": metric,
                    "BestAUROC": best,
                    "WinShare": share,
                }
            )
    return pd.DataFrame(records)


def add_win_counts(aggregate_df: pd.DataFrame, winners_df: pd.DataFrame) -> pd.DataFrame:
    if winners_df.empty:
        aggregate_df["WinCount"] = 0.0
        return aggregate_df

    wins = (
        winners_df.groupby("WinnerMetric", as_index=False)["WinShare"]
        .sum()
        .rename(columns={"WinnerMetric": "Metric", "WinShare": "WinCount"})
    )
    out = aggregate_df.merge(wins, on="Metric", how="left")
    out["WinCount"] = out["WinCount"].fillna(0.0)
    return out


def _plot_heatmap(matrix: pd.DataFrame, out_path: Path) -> None:
    # Canonical column labels (model aliases → PointNet++ etc.; metric aliases → CD etc.)
    col_labels = []
    for c in matrix.columns:
        lbl = canonical_model_label(c)
        if lbl == c:
            lbl = canonical_metric_label(c)
        col_labels.append(lbl)

    fig_h = max(5.5, 0.45 * len(matrix.index) + 2.5)
    fig_w = max(7.5, 1.0 * len(matrix.columns) + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    data = matrix.to_numpy(dtype=np.float64)
    finite = data[np.isfinite(data)]
    vmin = float(np.min(finite)) if finite.size > 0 else 0.0
    vmax = float(np.max(finite)) if finite.size > 0 else 1.0

    im = ax.imshow(data, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.grid(False)

    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=11)
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels(matrix.index, fontsize=11)
    # Title omitted per style guide

    # Annotate cells only when the matrix is small enough (style guide §7: N ≤ 10×10)
    n_rows, n_cols = data.shape
    if n_rows <= 10 and n_cols <= 10:
        norm_range = vmax - vmin if vmax > vmin else 1.0
        for i in range(n_rows):
            for j in range(n_cols):
                val = data[i, j]
                if np.isfinite(val):
                    norm_val = (val - vmin) / norm_range
                    color = "white" if norm_val < 0.55 else "black"
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9, color=color)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("AUROC", fontsize=11)
    cbar.ax.tick_params(labelsize=11)

    fig.tight_layout()
    save_figure(fig, str(out_path.with_suffix("")))
    plt.close(fig)
    log.info("Saved plot: %s", out_path)


def _plot_macro_bar(aggregate_df: pd.DataFrame, out_path: Path) -> None:
    names = aggregate_df["Metric"].tolist()
    means = aggregate_df["MacroMeanAUROC"].to_numpy(dtype=np.float64)
    stds = aggregate_df["MacroStdAUROC"].to_numpy(dtype=np.float64)
    color_lookup = {
        "APML": METRIC_COLORS["APML"],
        "CD": METRIC_COLORS["CD"],
        "EMD": METRIC_COLORS["EMD"],
        "HD": METRIC_COLORS["HD"],
    }
    bar_colors = [color_lookup.get(metric, MODEL_COLORS["PointNeXt"]) for metric in names]

    x = np.arange(len(names), dtype=np.float64)
    fig, ax = plt.subplots(figsize=(10, 5.5))

    bars = ax.bar(x, means, yerr=stds, capsize=4, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Macro-Average AUROC")
    ax.set_ylim(0.0, 1.02)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for b, val in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2.0, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    log.info("Saved plot: %s", out_path)


def _plot_auroc_boxplot(auroc_df: pd.DataFrame, metric_order: list[str], out_path: Path) -> None:
    data = [auroc_df.loc[auroc_df["Metric"] == m, "AUROC"].to_numpy(dtype=np.float64) for m in metric_order]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bp = ax.boxplot(data, labels=metric_order, patch_artist=True, showmeans=True)

    for patch in bp["boxes"]:
        patch.set_facecolor("#72B7B2")
        patch.set_alpha(0.8)

    ax.set_ylabel("AUROC")
    ax.set_ylim(0.0, 1.02)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    log.info("Saved plot: %s", out_path)


def _choose_representative_categories(matrix: pd.DataFrame) -> list[str]:
    if matrix.empty:
        return []

    mean_by_cat = matrix.mean(axis=1).sort_values(ascending=True)
    cats = mean_by_cat.index.tolist()
    if len(cats) <= 3:
        return cats

    hardest = cats[0]
    easiest = cats[-1]
    median = cats[len(cats) // 2]

    selected = []
    for c in [hardest, median, easiest]:
        if c not in selected:
            selected.append(c)
    return selected


def _plot_representative_rocs(
    scores_df: pd.DataFrame,
    metric_order: list[str],
    categories: list[str],
    out_path: Path,
) -> None:
    if not categories:
        return

    fig, axes = plt.subplots(1, len(categories), figsize=(6.5 * len(categories), 5.0), squeeze=False)
    axes = axes[0]

    for ax, cat in zip(axes, categories):
        df_cat = scores_df[scores_df["Category"] == cat]
        for metric in metric_order:
            g = df_cat[df_cat["Metric"] == metric]
            if g.empty:
                continue
            labels = g["Label"].to_numpy(dtype=np.int64)
            scores = g["Score"].to_numpy(dtype=np.float64)
            if len(np.unique(labels)) < 2:
                continue

            fpr, tpr, _ = roc_curve(labels, scores)
            auc = float(roc_auc_score(labels, scores))
            ax.plot(fpr, tpr, lw=1.8, label=f"{metric} ({auc:.3f})")

        ax.plot([0.0, 1.0], [0.0, 1.0], "k--", lw=1.0)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    log.info("Saved plot: %s", out_path)


def _plot_representative_score_distributions(
    scores_df: pd.DataFrame,
    representative_categories: list[str],
    best_metric: str,
    out_path: Path,
) -> None:
    if not representative_categories:
        return

    fig, axes = plt.subplots(1, len(representative_categories), figsize=(6.5 * len(representative_categories), 4.8), squeeze=False)
    axes = axes[0]

    for ax, cat in zip(axes, representative_categories):
        g = scores_df[(scores_df["Category"] == cat) & (scores_df["Metric"] == best_metric)]
        if g.empty:
            ax.axis("off")
            continue

        scores_good = g[g["Label"] == 0]["Score"].to_numpy(dtype=np.float64)
        scores_anom = g[g["Label"] == 1]["Score"].to_numpy(dtype=np.float64)
        if len(scores_good) == 0 or len(scores_anom) == 0:
            ax.axis("off")
            continue

        bins = 40
        ax.hist(scores_good, bins=bins, density=True, alpha=0.55, color=METRIC_COLORS["APML"], label="Good (label=0)")
        ax.hist(scores_anom, bins=bins, density=True, alpha=0.55, color=METRIC_COLORS["CD"], label="Anomaly (label=1)")
        ax.set_xlabel("Anomaly Score")
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    log.info("Saved plot: %s", out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate and visualize Experiment 57 anomaly-detection results.")
    parser.add_argument(
        "--results57-dir",
        type=Path,
        default=DEFAULT_RESULTS_57,
        help="Directory containing Experiment 57 CSV files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for aggregation CSVs and plots.",
    )
    return parser.parse_args()


def main() -> None:
    apply_thesis_style()
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    auroc_df, scores_df = _read_inputs(args.results57_dir)

    matrix = build_auroc_matrix(auroc_df)
    aggregate_df = build_aggregate_table(auroc_df, scores_df)
    winners_df = build_winner_table(auroc_df)
    aggregate_df = add_win_counts(aggregate_df, winners_df)

    matrix.to_csv(out_dir / "auroc_matrix.csv")
    aggregate_df.to_csv(out_dir / "aggregate_metrics.csv", index=False)
    winners_df.to_csv(out_dir / "per_category_winners.csv", index=False)
    log.info("Saved CSV: %s", out_dir / "auroc_matrix.csv")
    log.info("Saved CSV: %s", out_dir / "aggregate_metrics.csv")
    log.info("Saved CSV: %s", out_dir / "per_category_winners.csv")

    metric_order = matrix.columns.tolist()
    representative_categories = _choose_representative_categories(matrix)

    _plot_heatmap(matrix, out_dir / "auroc_heatmap.pdf")
    _plot_macro_bar(aggregate_df, out_dir / "macro_auroc_barchart.pdf")
    _plot_auroc_boxplot(auroc_df, metric_order, out_dir / "per_category_auroc_boxplot.pdf")
    _plot_representative_rocs(
        scores_df=scores_df,
        metric_order=metric_order,
        categories=representative_categories,
        out_path=out_dir / "roc_representative_categories.pdf",
    )

    if not aggregate_df.empty:
        best_metric = str(aggregate_df.iloc[0]["Metric"])
        _plot_representative_score_distributions(
            scores_df=scores_df,
            representative_categories=representative_categories,
            best_metric=best_metric,
            out_path=out_dir / "score_distributions_representative.pdf",
        )

    log.info("Experiment 58 complete. Output dir: %s", out_dir)


if __name__ == "__main__":
    main()
