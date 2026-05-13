# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 30: MedoidApproximationAndGeometryAwareSubsampling

Basic Idea:
Validate whether Chamfer Distance (CD) serves as a sufficiently accurate and computationally efficient approximation for Earth Mover's Distance (EMD) when determining the geometric medoid of a dataset.

Questions:
1. Does CD identify approximately the same medoid as EMD?
2. Does the ranking of models by closeness to the CD-medoid correlate with the ranking by closeness to the EMD-medoid?
3. Can CD be used to efficiently perform "Geometry-aware Subsampling" (curating the dataset)?
"""
import os
import sys
import time
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Apply thesis style
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from thesis_style import apply_thesis_style, FIGSIZE
apply_thesis_style()

from src.metrics.geometric import chamfer_distance_torch, sinkhorn_emd

# --- Configuration ---
CATEGORY_ID = "03001627"  # Chairs
NUM_MODELS = 500
NUM_POINTS = 4096
COMPUTE_BATCH_SIZE = 32  # Adjust based on VRAM

script_dir = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = Path(os.path.join(script_dir, '..', 'data', 'ShapeNet_4096_FPS'))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '30'))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_random_models(synset_id, num_models, seed=42):
    np.random.seed(seed)
    path = CACHE_ROOT / synset_id
    if not path.exists():
        print(f"Error: Cache path {path} not found.")
        return [], []
        
    all_files = [f for f in os.listdir(path) if f.endswith('.npy')]
    if len(all_files) < num_models:
        print(f"Warning: Only found {len(all_files)} models, requested {num_models}.")
        num_models = len(all_files)
        
    selected_files = np.random.choice(all_files, num_models, replace=False)
    
    filepaths = [path / f for f in selected_files]
    model_ids = [f.replace('.npy', '') for f in selected_files]
    
    return filepaths, model_ids

def compute_distance_matrix(clouds_tensor, metric_func, metric_name):
    n_samples = clouds_tensor.shape[0]
    matrix = np.zeros((n_samples, n_samples))
    
    print(f"\n--- Computing {metric_name} Matrix ---")
    t0 = time.time()
    
    for i in tqdm(range(n_samples), desc=f"{metric_name} Outer Loop"):
        row_dists = []
        for j in range(0, n_samples, COMPUTE_BATCH_SIZE):
            j_end = min(j + COMPUTE_BATCH_SIZE, n_samples)
            
            batch_b = clouds_tensor[j:j_end]
            real_batch_len = batch_b.shape[0]
            
            batch_a = clouds_tensor[i].unsqueeze(0).expand(real_batch_len, -1, -1)
            
            with torch.no_grad():
                try:
                    dists = metric_func(batch_a, batch_b)
                    row_dists.append(dists.cpu().numpy())
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print(f"\n[WARN] OOM in batch {j}-{j_end}. Retrying individually...")
                        torch.cuda.empty_cache()
                        for k in range(real_batch_len):
                            s_a = batch_a[k:k+1]
                            s_b = batch_b[k:k+1]
                            try:
                                dist = metric_func(s_a, s_b)
                                row_dists.append(dist.cpu().numpy())
                            except RuntimeError as e2:
                                print(f"Fatal OOM: {e2}")
                                sys.exit(1)
                    else:
                        raise e
                        
        matrix[i] = np.concatenate(row_dists)
        
    t_total = time.time() - t0
    print(f"{metric_name} computation took {t_total:.2f}s ({n_samples**2 / t_total:.2f} pairs/s)")
    return matrix, t_total

def plot_medoids(cd_cloud, emd_cloud, cd_id, emd_id, output_path):
    fig = plt.figure(figsize=(10, 5))
    
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(cd_cloud[:, 0], cd_cloud[:, 1], cd_cloud[:, 2], s=1, c='b')
    ax1.set_title(f"CD Medoid\n{cd_id}")
    ax1.axis('off')
    
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(emd_cloud[:, 0], emd_cloud[:, 1], emd_cloud[:, 2], s=1, c='r')
    ax2.set_title(f"EMD Medoid\n{emd_id}")
    ax2.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_correlation(cd_ranks, emd_ranks, spearman_rho, output_path):
    fig, ax = plt.subplots(figsize=FIGSIZE["square_illus"])
    ax.scatter(cd_ranks, emd_ranks, alpha=0.6, s=40, color="#4A7FC1", edgecolors="#CCCCCC", linewidth=0.5)
    ax.plot([0, len(cd_ranks)], [0, len(emd_ranks)], 'r--', alpha=0.7, linewidth=2.0, label="Perfect Correlation")
    ax.set_title(f"Rank Correlation: CD vs EMD (\\rho = {spearman_rho:.4f})", fontsize=14)
    ax.set_xlabel("Rank by CD to CD-Medoid", fontsize=13)
    ax.set_ylabel("Rank by EMD to EMD-Medoid", fontsize=13)
    ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.8)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    if not torch.cuda.is_available():
        print("WARNING: CUDA not found. This script requires a GPU.")
        return

    torch.set_grad_enabled(False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("--- Loading Data ---")
    filepaths, model_ids = get_random_models(CATEGORY_ID, NUM_MODELS)
    if not filepaths:
        return
        
    data_list = []
    for f in filepaths:
        pc = np.load(f)
        # Ensure we only take NUM_POINTS if the file has more
        if pc.shape[0] > NUM_POINTS:
            # Random subsample or just take first NUM_POINTS (since it's FPS, first N is also FPS)
            pc = pc[:NUM_POINTS, :]
        data_list.append(pc)
        
    all_clouds = torch.tensor(np.array(data_list), device=device, dtype=torch.float32)
    print(f"Loaded {len(data_list)} models. Tensor shape: {all_clouds.shape}")
    
    # Compute Matrices
    cd_matrix, cd_time = compute_distance_matrix(all_clouds, chamfer_distance_torch, "Chamfer Distance")
    emd_matrix, emd_time = compute_distance_matrix(all_clouds, sinkhorn_emd, "Sinkhorn EMD")
    
    # Identify Medoids
    # Medoid is the one with minimum sum of distances to all other points
    cd_sum_dists = cd_matrix.sum(axis=1)
    emd_sum_dists = emd_matrix.sum(axis=1)
    
    cd_medoid_idx = int(np.argmin(cd_sum_dists))
    emd_medoid_idx = int(np.argmin(emd_sum_dists))
    
    cd_medoid_id = model_ids[cd_medoid_idx]
    emd_medoid_id = model_ids[emd_medoid_idx]
    
    print(f"\n--- Medoid Results ---")
    print(f"CD Medoid Index: {cd_medoid_idx} (ID: {cd_medoid_id})")
    print(f"EMD Medoid Index: {emd_medoid_idx} (ID: {emd_medoid_id})")
    print(f"Medoids Match: {cd_medoid_idx == emd_medoid_idx}")
    
    # Distances to respective medoids
    cd_dists_to_medoid = cd_matrix[cd_medoid_idx, :]
    emd_dists_to_medoid = emd_matrix[emd_medoid_idx, :]
    
    # Ranks (0 is the medoid itself)
    cd_ranks = np.argsort(np.argsort(cd_dists_to_medoid))
    emd_ranks = np.argsort(np.argsort(emd_dists_to_medoid))
    
    # Spearman Correlation
    rho, p_val = spearmanr(cd_dists_to_medoid, emd_dists_to_medoid)
    print(f"Spearman Rank Correlation: {rho:.4f} (p-value: {p_val:.4e})")
    
    # IoU @ 100 (Top 100 - Closest to medoid)
    k = 100
    cd_top_k = set(np.argsort(cd_dists_to_medoid)[:k])
    emd_top_k = set(np.argsort(emd_dists_to_medoid)[:k])
    
    intersection = len(cd_top_k.intersection(emd_top_k))
    union = len(cd_top_k.union(emd_top_k))
    iou = intersection / union
    print(f"IoU @ {k} (Top 100): {iou:.4f} (Intersection: {intersection}, Union: {union})")
    
    # IoU @ 100 (Bottom 100 - Furthest from medoid / Outliers)
    cd_bottom_k = set(np.argsort(cd_dists_to_medoid)[-k:])
    emd_bottom_k = set(np.argsort(emd_dists_to_medoid)[-k:])
    
    intersection_bottom = len(cd_bottom_k.intersection(emd_bottom_k))
    union_bottom = len(cd_bottom_k.union(emd_bottom_k))
    iou_bottom = intersection_bottom / union_bottom
    print(f"IoU @ {k} (Bottom 100): {iou_bottom:.4f} (Intersection: {intersection_bottom}, Union: {union_bottom})")
    
    # Save Results
    results = {
        "num_models": NUM_MODELS,
        "num_points": NUM_POINTS,
        "category": CATEGORY_ID,
        "cd_time_seconds": cd_time,
        "cd_speed_pairs_per_sec": (NUM_MODELS**2) / cd_time,
        "emd_time_seconds": emd_time,
        "emd_speed_pairs_per_sec": (NUM_MODELS**2) / emd_time,
        "cd_medoid_idx": cd_medoid_idx,
        "cd_medoid_id": cd_medoid_id,
        "emd_medoid_idx": emd_medoid_idx,
        "emd_medoid_id": emd_medoid_id,
        "medoids_match": bool(cd_medoid_idx == emd_medoid_idx),
        "spearman_rho": float(rho),
        "spearman_p_value": float(p_val),
        "iou_at_100": float(iou),
        "iou_bottom_100": float(iou_bottom)
    }
    
    with open(OUTPUT_DIR / "medoid_indices.json", "w") as f:
        json.dump(results, f, indent=4)
        
    # Save matrices and model IDs
    np.save(OUTPUT_DIR / "cd_matrix.npy", cd_matrix)
    np.save(OUTPUT_DIR / "emd_matrix.npy", emd_matrix)
    with open(OUTPUT_DIR / "model_ids.json", "w") as f:
        json.dump(model_ids, f, indent=4)
        
    # Plots
    plot_correlation(cd_ranks, emd_ranks, rho, OUTPUT_DIR / "rank_correlation.png")
    
    cd_cloud = data_list[cd_medoid_idx]
    emd_cloud = data_list[emd_medoid_idx]
    plot_medoids(cd_cloud, emd_cloud, cd_medoid_id, emd_medoid_id, OUTPUT_DIR / "medoids_comparison.png")
    
    print(f"\nResults saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
