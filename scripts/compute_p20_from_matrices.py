#!/usr/bin/env python3
# This file was written by Max Bullach with assistance from GitHub Copilot.

"""Compute P@20 for saved retrieval matrices and print a LaTeX-ready summary table.

Does NOT run experiments; reads existing distance matrices (.pt) and metadata JSONs
and combines them with the saved retrieval CSVs for the requested set.
"""
import argparse
import json
from pathlib import Path
import sys
from typing import Optional
import numpy as np
import pandas as pd

try:
    import torch
except Exception as e:
    print("This script requires PyTorch to load .pt matrix files.", file=sys.stderr)
    raise


ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "final_retrieval_evaluation"

MODEL_DIRS = ["pointnet2", "pointnext", "dgcnn"]
MODEL_LABELS = {
    "pointnet2": "PointNet++ (MSG)",
    "pointnext": "PointNeXt",
    "dgcnn": "DGCNN",
}

GEOMETRIC_LABELS = {
    "CD": "Chamfer-Distanz",
    "EMD": "Earth Mover's Distance",
    "APML": "APML",
    "Hausdorff": "Hausdorff-Distanz",
}


def compute_p_at_k_from_matrix(matrix: np.ndarray, labels: np.ndarray, k: int) -> float:
    n = len(labels)
    scores = []
    for qi in range(n):
        d = matrix[qi].copy()
        d[qi] = np.inf
        idx = np.argsort(d)
        rel = (labels[idx] == labels[qi])
        scores.append(float(rel[:k].sum()) / k)
    return float(np.mean(scores))


def to_float(value):
    if value is None:
        return np.nan
    try:
        return float(value)
    except Exception:
        return np.nan


def get_overall_row(df: pd.DataFrame, metric_column: Optional[str] = None, metric_value: Optional[str] = None):
    if metric_column is not None and metric_value is not None and metric_column in df.columns:
        sel = df[metric_column].astype(str).str.lower() == metric_value.lower()
        if "Category" in df.columns:
            sel &= df["Category"] == "Overall"
        filt = df[sel]
        if not filt.empty:
            return filt.iloc[0]

    if "Category" in df.columns:
        filt = df[df["Category"] == "Overall"]
        if not filt.empty:
            return filt.iloc[0]

    return None


def process_model(model_key: str, set_name: str):
    model_dir = FINAL / model_key
    meta_path = model_dir / f"{set_name}_metadata.json"
    csv_path = model_dir / f"retrieval_metrics_{set_name}.csv"

    if not meta_path.exists() or not csv_path.exists():
        print(f"Skipping {model_key}: missing metadata or csv.")
        return None

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Prefer cosine matrix if present in metadata distance_matrices
    dm = meta.get("distance_matrices") or {}
    matrix_path = None
    if isinstance(dm, dict):
        if "cosine" in dm:
            matrix_path = Path(dm["cosine"])
        elif "Cosine" in dm:
            matrix_path = Path(dm["Cosine"])

    # Fallback: look for file matching pattern
    if matrix_path is None or not matrix_path.exists():
        # try common filename patterns
        candidates = list(model_dir.glob(f"{set_name}*Cosine*_matrix.pt")) + list(model_dir.glob(f"{set_name}*Cosine*matrix.pt"))
        if candidates:
            matrix_path = candidates[0]

    if matrix_path is None or not matrix_path.exists():
        print(f"No cosine matrix found for {model_key} in {model_dir}")
        return None

    # Load labels from resolved_entries in metadata
    resolved = meta.get("resolved_entries") or []

    labels = np.array([int(e.get("label")) for e in resolved], dtype=np.int64)

    matrix = torch.load(str(matrix_path))
    if isinstance(matrix, torch.Tensor):
        matrix = matrix.numpy()

    p20 = compute_p_at_k_from_matrix(matrix, labels, 20)

    # read existing csv to get mAP and P@1,P@5,P@10
    df = pd.read_csv(csv_path)
    metric_col = "DistanceMetric" if "DistanceMetric" in df.columns else ("Metric" if "Metric" in df.columns else None)
    row = get_overall_row(df, metric_column=metric_col, metric_value="Cosine")

    out = {
        "label": MODEL_LABELS.get(model_key, model_key),
        "mAP": None,
        "P@1": None,
        "P@5": None,
        "P@10": None,
        "P@20": p20,
    }

    if row is not None:
        out["mAP"] = to_float(row.get("mAP") or row.get("MAP"))
        out["P@1"] = to_float(row.get("P@1"))
        out["P@5"] = to_float(row.get("P@5"))
        out["P@10"] = to_float(row.get("P@10"))

    return out


def process_geometric(set_name: str):
    geom_csv = FINAL / "geometric" / f"retrieval_metrics_{set_name}.csv"
    if not geom_csv.exists():
        print(f"Skipping geometric metrics: missing CSV for {set_name}.")
        return []

    df = pd.read_csv(geom_csv)
    metric_col = "Metric" if "Metric" in df.columns else ("DistanceMetric" if "DistanceMetric" in df.columns else None)
    rows = []

    for metric_key, label in GEOMETRIC_LABELS.items():
        row = get_overall_row(df, metric_column=metric_col, metric_value=metric_key)
        if row is None:
            print(f"Skipping geometric row {metric_key}: overall row not found.")
            continue

        rows.append(
            {
                "label": label,
                "mAP": to_float(row.get("mAP") or row.get("MAP")),
                "P@1": to_float(row.get("P@1")),
                "P@5": to_float(row.get("P@5")),
                "P@10": to_float(row.get("P@10")),
                "P@20": to_float(row.get("P@20")),
            }
        )

    return rows


def main():
    parser = argparse.ArgumentParser(description="Compute and print P@20 for retrieval summaries.")
    parser.add_argument("--set-name", default="SetSemantic", help="Evaluation set name, e.g. SetSemantic")
    args = parser.parse_args()

    set_name = args.set_name
    results = []
    results.extend(process_geometric(set_name))
    for key in MODEL_DIRS:
        r = process_model(key, set_name)
        if r:
            results.append(r)

    # print LaTeX-ready table rows in the same order as the document table
    print("\nLaTeX table rows:")
    for r in results:
        print(
            f"{r['label']:24s} & {r['mAP']:.4f} & {r['P@1']:.4f} & {r['P@5']:.4f} & {r['P@10']:.4f} & {r['P@20']:.4f} \\")


if __name__ == "__main__":
    main()
