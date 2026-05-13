# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 36: Semantic Medoid Identification & Outlier Pruning

Objective:
Use the precomputed PointNet++ distance matrices from Experiment 33 to identify
semantic medoids and prune long-tail outliers for each category.

For each category and for each semantic metric (L2 and Cosine):
1. Load N x N distance matrix + model IDs from `results/33/<category_id>/`.
2. Find the medoid (minimum row-sum distance).
3. Rank models by distance to medoid.
4. Remove the farthest OUTLIER_PERCENTAGE models.
5. Save histogram + medoid metadata + outlier and clean pools.

Artifacts per category in `results/36/<category_id>/`:
- `l2_histogram.png`, `cos_histogram.png`
- `l2_medoid_info.json`, `cos_medoid_info.json`
- `l2_outliers.json`, `cos_outliers.json`
- `l2_clean_pool.json`, `cos_clean_pool.json`
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

# Apply thesis style
sys.path.insert(0, os.path.join(project_root, 'src'))
from thesis_style import apply_thesis_style, FIGSIZE, METRIC_COLORS
apply_thesis_style()


# --- Configuration ---
CATEGORIES = {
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

OUTLIER_PERCENTAGE = 0.10
INPUT_BASE_DIR = Path(project_root) / "results" / "33"
OUTPUT_BASE_DIR = Path(project_root) / "results" / "36"
METRICS = {
    "l2": "pointnet_l2_matrix.npy",
    "cos": "pointnet_cos_matrix.npy",
}


def load_inputs(category_id, matrix_filename):
    """Load matrix and ordered model IDs for one category."""
    input_dir = INPUT_BASE_DIR / category_id
    matrix_path = input_dir / matrix_filename
    model_ids_path = input_dir / "model_ids.json"

    if not matrix_path.exists():
        raise FileNotFoundError(f"Missing matrix file: {matrix_path}")
    if not model_ids_path.exists():
        raise FileNotFoundError(f"Missing model_ids file: {model_ids_path}")

    matrix = np.load(matrix_path)
    with open(model_ids_path, "r") as f:
        model_ids = json.load(f)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected square matrix, got shape {matrix.shape} for {matrix_path}")

    if matrix.shape[0] != len(model_ids):
        raise ValueError(
            "Matrix size and model_ids length mismatch: "
            f"{matrix.shape[0]} vs {len(model_ids)} in {category_id}"
        )

    return matrix, model_ids


def compute_medoid_split(matrix, model_ids, outlier_percentage):
    """Compute medoid and split model IDs into clean/outlier sets."""
    n_total = len(model_ids)
    if n_total == 0:
        raise ValueError("No models available for medoid computation")

    sum_dists = matrix.sum(axis=1)
    medoid_idx = int(np.argmin(sum_dists))
    medoid_id = model_ids[medoid_idx]

    dists_to_medoid = matrix[medoid_idx, :]
    sorted_indices = np.argsort(dists_to_medoid)

    num_outliers = int(n_total * outlier_percentage)

    if num_outliers <= 0:
        outlier_indices = np.array([], dtype=np.int64)
        clean_indices = sorted_indices
        cutoff_dist = float(np.max(dists_to_medoid))
    else:
        outlier_indices = sorted_indices[-num_outliers:]
        clean_indices = sorted_indices[:-num_outliers]
        cutoff_dist = float(dists_to_medoid[sorted_indices[-num_outliers]])

    outlier_ids = [model_ids[i] for i in outlier_indices]
    clean_ids = [model_ids[i] for i in clean_indices]

    return {
        "n_total": n_total,
        "medoid_idx": medoid_idx,
        "medoid_id": medoid_id,
        "num_outliers": int(num_outliers),
        "num_clean": int(len(clean_ids)),
        "cutoff_dist": cutoff_dist,
        "dists_to_medoid": dists_to_medoid,
        "outlier_ids": outlier_ids,
        "clean_ids": clean_ids,
    }


def plot_histogram(dists, cutoff, category_name, metric_name, output_path):
    """Save histogram of distances to medoid with cutoff line."""
    fig, ax = plt.subplots(figsize=FIGSIZE["distribution"])
    
    # Use metric-specific color for histogram
    hist_color = METRIC_COLORS.get(metric_name.upper() if metric_name.upper() in METRIC_COLORS else "CD", "#4A7FC1")
    
    ax.hist(dists, bins=100, color=hist_color, edgecolor="#CCCCCC", alpha=0.7, linewidth=0.5)
    ax.axvline(
        cutoff,
        color="#D63030",  # Coral Red for emphasis
        linestyle="dashed",
        linewidth=2.0,
        label=f"Outlier Cutoff ({OUTLIER_PERCENTAGE * 100:.0f}%)",
    )
    ax.set_title(f"Distribution of PointNet {metric_name.upper()} Distances to Medoid ({category_name})", fontsize=14)
    ax.set_xlabel(f"PointNet {metric_name.upper()} Distance", fontsize=13)
    ax.set_ylabel("Frequency", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle='-', linewidth=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def process_category(category_id, category_name):
    print("\n" + "=" * 70)
    print(f"Processing Category: {category_name} ({category_id})")
    print("=" * 70)

    output_dir = OUTPUT_BASE_DIR / category_id
    output_dir.mkdir(parents=True, exist_ok=True)

    for metric_name, matrix_filename in METRICS.items():
        print(f"\n  Metric: {metric_name.upper()}")

        matrix, model_ids = load_inputs(category_id, matrix_filename)
        stats = compute_medoid_split(matrix, model_ids, OUTLIER_PERCENTAGE)

        print(
            f"  Medoid index: {stats['medoid_idx']} (ID: {stats['medoid_id']}) | "
            f"Outliers: {stats['num_outliers']} | Clean: {stats['num_clean']}"
        )

        plot_histogram(
            stats["dists_to_medoid"],
            stats["cutoff_dist"],
            category_name,
            metric_name,
            output_dir / f"{metric_name}_histogram.png",
        )

        medoid_info = {
            "category_id": category_id,
            "category_name": category_name,
            "metric": metric_name,
            "total_models": stats["n_total"],
            "medoid_id": stats["medoid_id"],
            "medoid_index": stats["medoid_idx"],
            "cutoff_distance": stats["cutoff_dist"],
            "num_outliers": stats["num_outliers"],
            "num_clean": stats["num_clean"],
            "outlier_percentage": OUTLIER_PERCENTAGE,
        }

        with open(output_dir / f"{metric_name}_medoid_info.json", "w") as f:
            json.dump(medoid_info, f, indent=4)

        with open(output_dir / f"{metric_name}_outliers.json", "w") as f:
            json.dump(stats["outlier_ids"], f, indent=4)

        with open(output_dir / f"{metric_name}_clean_pool.json", "w") as f:
            json.dump(stats["clean_ids"], f, indent=4)

    print(f"\n  Completed category: {category_name}")


def main():
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Starting Experiment 36 for {len(CATEGORIES)} categories...")

    for category_id, category_name in CATEGORIES.items():
        try:
            process_category(category_id, category_name)
        except Exception as exc:
            print(f"\n[ERROR] Failed category {category_name} ({category_id}): {exc}")
            print("Continuing with next category...")

    print("\n" + "=" * 70)
    print("Experiment 36 completed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
