# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 31: Two-Stage Category Curating (Outlier Pruning & EMD Subsampling)

Basic Idea:
Apply the insights from Experiment 30: CD identifies geometric outliers robustly but is less accurate for the geometric core.
Implement a two-stage process:
1 (Coarse): Use CD on the full dataset to prune "Long-Tail" outliers.
2 (Fine): Use EMD on a smaller pool of the remaining "clean" models to select a bias-free "Curated Subset".

Questions:
1. How effective is CD at pruning the geometric long-tail?
2. Can we generate a precise "Curated Subset" using EMD on the pruned dataset?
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
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.metrics.geometric import chamfer_distance_torch, sinkhorn_emd

# --- Configuration ---
CATEGORY_ID = "03001627"  # Chairs
NUM_POINTS = 4096
COMPUTE_BATCH_SIZE = 64  # Adjust based on VRAM
OUTLIER_PERCENTAGE = 0.10
EMD_POOL_SIZE = 1000
CURATED_SIZE = 100

script_dir = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = Path(os.path.join(script_dir, '..', 'data', 'ShapeNet_4096_FPS'))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '31', CATEGORY_ID))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_all_models(synset_id):
    path = CACHE_ROOT / synset_id
    if not path.exists():
        print(f"Error: Cache path {path} not found.")
        return [], []
        
    all_files = sorted([f for f in os.listdir(path) if f.endswith('.npy')])
    
    filepaths = [path / f for f in all_files]
    model_ids = [f.replace('.npy', '') for f in all_files]
    
    return filepaths, model_ids

def compute_distance_matrix(clouds_tensor, metric_func, metric_name):
    n_samples = clouds_tensor.shape[0]
    matrix = np.zeros((n_samples, n_samples))
    
    print(f"\n--- Computing {metric_name} Matrix ({n_samples}x{n_samples}) ---")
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

def plot_histogram(dists, cutoff, output_path):
    plt.figure(figsize=(10, 6))
    plt.hist(dists, bins=100, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(cutoff, color='red', linestyle='dashed', linewidth=2, label=f'Outlier Cutoff ({OUTLIER_PERCENTAGE*100}%)')
    plt.title("Distribution of Chamfer Distances to Medoid")
    plt.xlabel("Chamfer Distance")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(axis='y', alpha=0.75)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def main():
    if not torch.cuda.is_available():
        print("WARNING: CUDA not found. This script requires a GPU.")
        return

    torch.set_grad_enabled(False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("--- Loading Data ---")
    filepaths, model_ids = get_all_models(CATEGORY_ID)
    if not filepaths:
        return
        
    data_list = []
    for f in tqdm(filepaths, desc="Loading point clouds"):
        pc = np.load(f)
        if pc.shape[0] > NUM_POINTS:
            pc = pc[:NUM_POINTS, :]
        data_list.append(pc)
        
    all_clouds = torch.tensor(np.array(data_list), device=device, dtype=torch.float32)
    n_total = len(data_list)
    print(f"Loaded {n_total} models. Tensor shape: {all_clouds.shape}")
    
    # ==========================================
    # STAGE 1: Chamfer Distance (Outlier Pruning)
    # ==========================================
    print("\n" + "="*50)
    print("STAGE 1: Chamfer Distance (Outlier Pruning)")
    print("="*50)
    
    cd_matrix, cd_time = compute_distance_matrix(all_clouds, chamfer_distance_torch, "Chamfer Distance")
    
    # Save full CD matrix and IDs
    np.save(OUTPUT_DIR / "cd_matrix_full.npy", cd_matrix)
    with open(OUTPUT_DIR / "cd_full_model_ids.json", "w") as f:
        json.dump(model_ids, f, indent=4)
    
    # Find CD Medoid
    cd_sum_dists = cd_matrix.sum(axis=1)
    cd_medoid_idx = int(np.argmin(cd_sum_dists))
    cd_medoid_id = model_ids[cd_medoid_idx]
    print(f"CD Medoid Index: {cd_medoid_idx} (ID: {cd_medoid_id})")
    
    # Sort by distance to medoid
    cd_dists_to_medoid = cd_matrix[cd_medoid_idx, :]
    sorted_indices = np.argsort(cd_dists_to_medoid)
    
    # Identify outliers (worst 10%)
    num_outliers = int(n_total * OUTLIER_PERCENTAGE)
    outlier_indices = sorted_indices[-num_outliers:]
    clean_indices = sorted_indices[:-num_outliers]
    
    outlier_ids = [model_ids[i] for i in outlier_indices]
    clean_ids = [model_ids[i] for i in clean_indices]
    
    cutoff_dist = cd_dists_to_medoid[sorted_indices[-num_outliers]]
    
    print(f"Identified {num_outliers} outliers (Cutoff distance: {cutoff_dist:.4f})")
    print(f"Remaining clean models: {len(clean_indices)}")
    
    # Save outliers
    with open(OUTPUT_DIR / "outliers.json", "w") as f:
        json.dump(outlier_ids, f, indent=4)
        
    # Plot histogram
    plot_histogram(cd_dists_to_medoid, cutoff_dist, OUTPUT_DIR / "cd_histogram.png")
    
    # ==========================================
    # STAGE 2: EMD (Core Curation)
    # ==========================================
    print("\n" + "="*50)
    print("STAGE 2: EMD (Core Curation)")
    print("="*50)
    
    # Select 1000 random models from the clean pool
    np.random.seed(42) # For reproducibility
    if len(clean_indices) < EMD_POOL_SIZE:
        print(f"Warning: Clean pool size ({len(clean_indices)}) is smaller than requested EMD pool size ({EMD_POOL_SIZE}). Using all clean models.")
        pool_indices = clean_indices
    else:
        pool_indices = np.random.choice(clean_indices, EMD_POOL_SIZE, replace=False)
        
    pool_clouds = all_clouds[pool_indices]
    pool_model_ids = [model_ids[i] for i in pool_indices]
    
    print(f"Selected {len(pool_indices)} models for EMD computation.")
    
    # Compute EMD Matrix
    emd_matrix, emd_time = compute_distance_matrix(pool_clouds, sinkhorn_emd, "Sinkhorn EMD")
    
    # Save EMD matrix and IDs
    np.save(OUTPUT_DIR / "emd_matrix_1000.npy", emd_matrix)
    with open(OUTPUT_DIR / "emd_pool_model_ids.json", "w") as f:
        json.dump(pool_model_ids, f, indent=4)
        
    # Find EMD Medoid
    emd_sum_dists = emd_matrix.sum(axis=1)
    emd_medoid_idx = int(np.argmin(emd_sum_dists))
    emd_medoid_id = pool_model_ids[emd_medoid_idx]
    print(f"EMD Medoid Index (in pool): {emd_medoid_idx} (ID: {emd_medoid_id})")
    
    # Sort by distance to EMD medoid
    emd_dists_to_medoid = emd_matrix[emd_medoid_idx, :]
    emd_sorted_indices = np.argsort(emd_dists_to_medoid)
    
    # Select top 100 curated models
    curated_indices = emd_sorted_indices[:CURATED_SIZE]
    curated_ids = [pool_model_ids[i] for i in curated_indices]
    
    # Select 100 random models from the clean pool (Baseline)
    random_indices = np.random.choice(len(pool_indices), CURATED_SIZE, replace=False)
    random_ids = [pool_model_ids[i] for i in random_indices]
    
    print(f"Selected {len(curated_ids)} curated models and {len(random_ids)} random baseline models.")
    
    # Save curated and random lists
    with open(OUTPUT_DIR / "curated_100.json", "w") as f:
        json.dump(curated_ids, f, indent=4)
        
    with open(OUTPUT_DIR / "random_100.json", "w") as f:
        json.dump(random_ids, f, indent=4)
        
    # Save summary
    summary = {
        "category": CATEGORY_ID,
        "total_models": n_total,
        "outlier_percentage": OUTLIER_PERCENTAGE,
        "num_outliers": num_outliers,
        "cd_cutoff_distance": float(cutoff_dist),
        "cd_medoid_id": cd_medoid_id,
        "emd_pool_size": len(pool_indices),
        "emd_medoid_id": emd_medoid_id,
        "curated_size": len(curated_ids),
        "cd_compute_time_s": cd_time,
        "emd_compute_time_s": emd_time
    }
    
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=4)
        
    print(f"\nAll results saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
