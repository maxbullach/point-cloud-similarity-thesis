# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Thesis Graphics: Chapter 4 - Results Heatmaps and Matrices
Generates:
  9. Per-category mAP heatmap (10×7)
  12. Top-10 confusion matrix
From Experiment 44 retrieval evaluation data.
"""

import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from thesis_style import apply_thesis_style, FIGSIZE, METRIC_COLORS, MODEL_COLORS

apply_thesis_style()

FINAL_ROOT = PROJECT_ROOT / "results" / "final_retrieval_evaluation"
PLOTS_DIR = Path(__file__).resolve().parent.parent / "images"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_ORDER = [
    "Chair", "Sofa", "Table", "Bench", "Airplane",
    "Car", "Watercraft", "Rifle", "Lamp", "Guitar"
]

METRIC_ORDER = ["CD", "EMD", "Hausdorff", "APML", "PointNet2", "PointNeXt", "DGCNN"]

SYNSET_TO_CATEGORY = {
    "03001627": "Chair",
    "04256520": "Sofa",
    "04379243": "Table",
    "02828884": "Bench",
    "02691156": "Airplane",
    "02958343": "Car",
    "04530566": "Watercraft",
    "04090263": "Rifle",
    "03636649": "Lamp",
    "03467517": "Guitar",
}


def load_metadata(dataset: str = "SetRandom") -> dict:
    """Load metadata for a given dataset."""
    meta_path = FINAL_ROOT / "geometric" / f"{dataset}_metadata.json"
    if not meta_path.exists():
        meta_path = FINAL_ROOT / "pointnet2" / f"{dataset}_metadata.json"
    
    with meta_path.open("r") as f:
        return json.load(f)


def load_geometric_metrics(dataset: str = "SetRandom") -> dict:
    """Load geometric baseline metrics (CD, EMD, HD, APML)."""
    metrics_path = FINAL_ROOT / "geometric" / f"{dataset}_metadata.json"
    with metrics_path.open("r") as f:
        meta = json.load(f)
    
    # Extract mAP from metadata
    result = {}
    if "geometric_metrics" in meta:
        for metric, data in meta["geometric_metrics"].items():
            result[metric] = data.get("mAP", np.nan)
    
    return result


def build_per_category_heatmap(dataset: str = "SetRandom") -> tuple:
    """
    Build 10×7 heatmap: categories × metrics (CD, EMD, HD, APML, PN2, PNX, DGCNN).
    Returns (data_matrix, category_list, metric_list).
    """
    categories = CATEGORY_ORDER
    metrics = METRIC_ORDER
    
    data = np.full((len(categories), len(metrics)), np.nan)
    
    # Load retrieval metrics CSV files from each model
    try:
        # Geometric baseline metrics (CD, EMD, HD, APML)
        geo_path = FINAL_ROOT / "geometric" / f"{dataset}_metadata.json"
        if geo_path.exists():
            with geo_path.open("r") as f:
                meta = json.load(f)
            
            # Extract per-category mAP
            if "per_category_results" in meta:
                for cat_idx, cat in enumerate(categories):
                    if cat in meta["per_category_results"]:
                        cat_data = meta["per_category_results"][cat]
                        for metric_idx, metric in enumerate(["CD", "EMD", "Hausdorff", "APML"]):
                            if metric in cat_data:
                                data[cat_idx, metric_idx] = cat_data[metric].get("mAP", np.nan)
        
        # ML model metrics
        for model_idx, model in enumerate(["PointNet2", "PointNeXt", "DGCNN"]):
            model_lower = model.replace("PointNet2", "pointnet2").replace("PointNeXt", "pointnext").lower()
            csv_path = FINAL_ROOT / model_lower / f"retrieval_metrics_{dataset}.csv"
            
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                metric_col = 4 + model_idx
                
                for cat_idx, cat in enumerate(categories):
                    cat_df = df[df["category"] == cat]
                    if not cat_df.empty:
                        map_val = cat_df["mAP"].mean()
                        data[cat_idx, metric_col] = map_val
    
    except Exception as e:
        print(f"Warning: Error loading per-category data: {e}")
    
    return data, categories, metrics


def plot_per_category_heatmap(dataset: str = "SetRandom", title_suffix: str = ""):
    """Plot and save per-category mAP heatmap."""
    data, categories, metrics = build_per_category_heatmap(dataset)
    
    # Replace any NaN with 0 for visualization
    data_plot = np.nan_to_num(data, nan=0.0)
    
    fig, ax = plt.subplots(figsize=FIGSIZE["matrix"])
    
    sns.heatmap(
        data_plot,
        annot=True,
        fmt=".2f",
        cmap=plt.cm.viridis,
        cbar_kws={"label": "mAP"},
        xticklabels=metrics,
        yticklabels=categories,
        ax=ax,
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="#FFFFFF",
        cbar=True,
        annot_kws={"size": 8}
    )
    
    ax.set_xlabel("Metric / Model", fontsize=13, fontweight="normal")
    ax.set_ylabel("ShapeNet Category", fontsize=13, fontweight="normal")
    plt.title(f"Per-Category mAP Heatmap ({dataset}){title_suffix}", fontsize=14, pad=20)
    
    fig.tight_layout()
    
    output_path = PLOTS_DIR / f"09_per_category_heatmap_{dataset.lower()}.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", format="pdf")
    print(f"Saved: {output_path}")
    
    plt.close(fig)


def build_confusion_matrix(model: str = "PointNeXt", dataset: str = "SetRandom") -> tuple:
    """
    Build normalized confusion matrix for top-10 retrieval.
    Returns (confusion_matrix, category_list).
    """
    categories = CATEGORY_ORDER
    matrix = np.zeros((len(categories), len(categories)))
    
    try:
        # Load cosine similarity matrix
        model_lower = model.lower()
        matrix_path = FINAL_ROOT / model_lower / f"{dataset}_{model}_Cosine_matrix.pt"
        
        if matrix_path.exists():
            sim_matrix = torch.load(matrix_path, map_location="cpu").numpy()
            
            # Load metadata to get query/db assignments
            meta_path = FINAL_ROOT / model_lower / f"{dataset}_metadata.json"
            with meta_path.open("r") as f:
                meta = json.load(f)
            
            # Build confusion matrix from top-10 retrievals
            query_categories = meta.get("query_categories", [])
            db_categories = meta.get("db_categories", [])
            
            if query_categories and db_categories:
                for q_idx, q_cat_name in enumerate(query_categories[:len(sim_matrix)]):
                    # Get category index
                    q_cat_idx = CATEGORY_ORDER.index(q_cat_name) if q_cat_name in CATEGORY_ORDER else -1
                    if q_cat_idx == -1:
                        continue
                    
                    # Get top-10 retrievals
                    top_10_indices = np.argsort(sim_matrix[q_idx])[-10:][::-1]
                    
                    for idx in top_10_indices:
                        if idx < len(db_categories):
                            db_cat_name = db_categories[idx]
                            db_cat_idx = CATEGORY_ORDER.index(db_cat_name) if db_cat_name in CATEGORY_ORDER else -1
                            if db_cat_idx >= 0:
                                matrix[q_cat_idx, db_cat_idx] += 1
            
            # Normalize by row (queries)
            row_sums = matrix.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            matrix = matrix / row_sums
    
    except Exception as e:
        print(f"Warning: Error building confusion matrix: {e}")
    
    return matrix, categories


def plot_confusion_matrix(model: str = "PointNeXt", dataset: str = "SetRandom"):
    """Plot and save confusion matrix for top-10 retrieval."""
    matrix, categories = build_confusion_matrix(model, dataset)
    
    fig, ax = plt.subplots(figsize=FIGSIZE["matrix"])
    
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap=plt.cm.Blues,
        cbar_kws={"label": "Normalized Count"},
        xticklabels=categories,
        yticklabels=categories,
        ax=ax,
        vmin=0,
        vmax=0.5,
        linewidths=0.5,
        linecolor="#FFFFFF",
        cbar=True,
        annot_kws={"size": 7}
    )
    
    ax.set_xlabel("Retrieved Category", fontsize=13, fontweight="normal")
    ax.set_ylabel("Query Category", fontsize=13, fontweight="normal")
    plt.title(f"Confusion Matrix - Top-10 Retrieval ({model}, {dataset})", 
              fontsize=14, pad=20)
    
    # Rotate labels for readability
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    
    fig.tight_layout()
    
    output_path = PLOTS_DIR / f"12_confusion_matrix_{model.lower()}_{dataset.lower()}.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", format="pdf")
    print(f"Saved: {output_path}")
    
    plt.close(fig)


def main():
    """Generate all heatmap and matrix visualizations."""
    print("=" * 70)
    print("Generating Chapter 4 - Heatmaps and Matrices")
    print("=" * 70)
    
    # Graphic 9: Per-category mAP heatmap
    print("\n[9/15] Per-category mAP heatmap...")
    plot_per_category_heatmap(dataset="SetRandom")
    
    # Graphic 12: Confusion matrix
    print("\n[12/15] Confusion matrix (PointNeXt)...")
    plot_confusion_matrix(model="PointNeXt", dataset="SetRandom")
    
    print("\n" + "=" * 70)
    print("Chapter 4 - Heatmaps and Matrices: Complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
