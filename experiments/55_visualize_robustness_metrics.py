# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 55: Visualize Robustness Metrics (mAP)

Creates a grouped bar chart for 7 measures across 4 robustness conditions:
    - clean (baseline from retrieval evaluation)
    - jittered
    - shifted
    - rotated

Measures:
    - Chamfer, EMD, APML, Hausdorff, PointNet++, PointNeXt, DGCNN

Data sources:
    - results/robustness_tests/robustness_geometric.csv
    - results/robustness_tests/robustness_pointnet2.csv
    - results/robustness_tests/robustness_pointnext.csv
    - results/robustness_tests/robustness_dgcnn.csv
    - results/final_retrieval_evaluation/*/retrieval_metrics_SetRandom.csv (clean baseline)

Output:
        - results/robustness_tests/robustness_map_barchart.pdf
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Add project root to path
SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

sys.path.insert(0, os.path.join(str(PROJECT_ROOT), 'src'))

# Apply thesis style
from thesis_style import (
    apply_thesis_style, FIGSIZE, METRIC_COLORS, MODEL_COLORS,
    canonical_metric_label, HATCH_STYLES,
    add_group_separator, add_axis_group_header,
)
import matplotlib.colors as mcolors
apply_thesis_style()


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


ROBUSTNESS_DIR = PROJECT_ROOT / "results" / "robustness_tests"
FINAL_EVAL_DIR = PROJECT_ROOT / "results" / "final_retrieval_evaluation"
OUT_PATH = ROBUSTNESS_DIR / "robustness_map_barchart.pdf"

CONDITIONS = ["clean", "jittered", "shifted", "rotated"]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")
    return pd.read_csv(path)


def _select_overall_map(
    df: pd.DataFrame,
    metric_col: str,
    metric_value: str,
    perturbation: str | None = None,
) -> float:
    mask = df["Category"].astype(str).str.lower() == "overall"
    mask &= df[metric_col].astype(str).str.lower() == metric_value.lower()

    if perturbation is not None:
        if "Perturbation" not in df.columns:
            raise ValueError("Expected 'Perturbation' column in robustness CSV.")
        mask &= df["Perturbation"].astype(str).str.lower() == perturbation.lower()

    rows = df.loc[mask, "mAP"]
    if rows.empty:
        raise ValueError(
            f"No row found for Category=Overall, {metric_col}={metric_value}, "
            f"Perturbation={perturbation}"
        )
    return float(rows.iloc[0])


def load_geometric_series() -> list[dict]:
    robust_path = ROBUSTNESS_DIR / "robustness_geometric.csv"
    baseline_path = FINAL_EVAL_DIR / "geometric" / "retrieval_metrics_SetRandom.csv"

    robust_df = _read_csv(robust_path)
    baseline_df = _read_csv(baseline_path)

    # Robustness CSV uses full names, baseline CSV uses short metric IDs.
    # Order follows METRIC_ORDER: CD, EMD, HD, APML
    metric_pairs = [
        ("Chamfer", "CD"),
        ("EMD", "EMD"),
        ("Hausdorff", "Hausdorff"),
        ("APML", "APML"),
    ]

    records: list[dict] = []
    for robust_metric, baseline_metric in metric_pairs:
        values = {
            "clean": _select_overall_map(
                baseline_df,
                metric_col="Metric",
                metric_value=baseline_metric,
            )
        }
        for cond in ["jittered", "shifted", "rotated"]:
            values[cond] = _select_overall_map(
                robust_df,
                metric_col="DistanceMetric",
                metric_value=robust_metric,
                perturbation=cond,
            )

        records.append({"label": canonical_metric_label(robust_metric), **values})

    return records


def load_model_series(model_name: str, chosen_metric: str) -> dict:
    model_key = model_name.lower()
    robust_path = ROBUSTNESS_DIR / f"robustness_{model_key}.csv"
    baseline_path = FINAL_EVAL_DIR / model_key / "retrieval_metrics_SetRandom.csv"

    robust_df = _read_csv(robust_path)
    baseline_df = _read_csv(baseline_path)

    label_map = {
        "pointnet2": "PointNet++",
        "pointnext": "PointNeXt",
        "dgcnn": "DGCNN",
    }
    label = label_map.get(model_key, model_name)

    values = {
        "clean": _select_overall_map(
            baseline_df,
            metric_col="DistanceMetric",
            metric_value=chosen_metric,
        )
    }
    for cond in ["jittered", "shifted", "rotated"]:
        values[cond] = _select_overall_map(
            robust_df,
            metric_col="DistanceMetric",
            metric_value=chosen_metric,
            perturbation=cond,
        )

    return {"label": label, **values}


def _darken(hex_color: str, factor: float = 0.10) -> str:
    """Return a color darkened by `factor` (0–1)."""
    r, g, b = mcolors.to_rgb(hex_color)
    return mcolors.to_hex((r * (1 - factor), g * (1 - factor), b * (1 - factor)))


def build_plot(records: list[dict], output_path: Path) -> None:
    labels = [r["label"] for r in records]
    x = np.arange(len(labels), dtype=np.float64)

    width = 0.2
    offsets = {
        "clean": -1.5 * width,
        "jittered": -0.5 * width,
        "shifted": 0.5 * width,
        "rotated": 1.5 * width,
    }

    # Use semantic colors from thesis style
    colors = {
        "clean": METRIC_COLORS["CD"],     # Coral Red
        "jittered": METRIC_COLORS["EMD"],  # Steel Blue
        "shifted": METRIC_COLORS["HD"],    # Amber
        "rotated": METRIC_COLORS["APML"],  # Sage Green
    }

    fig, ax = plt.subplots(figsize=FIGSIZE["wide"])

    hatches = {
        "clean":    HATCH_STYLES[0],
        "jittered": HATCH_STYLES[1],
        "shifted":  HATCH_STYLES[2],
        "rotated":  HATCH_STYLES[3],
    }

    for cond in CONDITIONS:
        y = [r[cond] for r in records]
        ax.bar(x + offsets[cond], y, width=width, label=cond.capitalize(), color=colors[cond],
               edgecolor=_darken(colors[cond]), linewidth=0.5, hatch=hatches[cond])

    ax.axhline(y=0.1, linestyle="--", color="#404040", linewidth=1.0, zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center")
    ax.set_ylabel("mAP", fontsize=13)
    # Title omitted per style guide
    ax.grid(axis="y")  # style (solid, alpha=0.8) governed by apply_thesis_style() rcParams
    ax.grid(False, axis="x")  # suppress vertical grid lines from rcParams
    ax.legend(fontsize=11)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    # Save as PDF instead of PNG
    output_path_pdf = output_path.with_suffix(".pdf")
    fig.savefig(output_path_pdf, dpi=300, bbox_inches="tight", format="pdf")
    plt.close(fig)

    log.info("Saved plot: %s", output_path_pdf)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize robustness mAP bar chart.")
    parser.add_argument(
        "--pointnet2-metric",
        type=str,
        default="Cosine",
        choices=["Cosine", "L2", "cosine", "l2"],
        help="Distance metric to use for PointNet++ bars.",
    )
    parser.add_argument(
        "--pointnext-metric",
        type=str,
        default="Cosine",
        choices=["Cosine", "L2", "cosine", "l2"],
        help="Distance metric to use for PointNeXt bars.",
    )
    parser.add_argument(
        "--dgcnn-metric",
        type=str,
        default="Cosine",
        choices=["Cosine", "L2", "cosine", "l2"],
        help="Distance metric to use for DGCNN bars.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT_PATH.with_suffix(".pdf"),
        help="Output PDF path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    p2_metric = str(args.pointnet2_metric).capitalize()
    pn_metric = str(args.pointnext_metric).capitalize()
    dg_metric = str(args.dgcnn_metric).capitalize()

    # Order follows METHOD_ORDER: models first (PointNet++, DGCNN, PointNeXt), then metrics
    records = []
    records.append(load_model_series("pointnet2", p2_metric))
    records.append(load_model_series("dgcnn", dg_metric))
    records.append(load_model_series("pointnext", pn_metric))
    records.extend(load_geometric_series())

    build_plot(records, output_path=args.output)


if __name__ == "__main__":
    main()
