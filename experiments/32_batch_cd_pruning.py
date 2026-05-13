# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 32: Full Category Chamfer Distance & Outlier Pruning (10 Classes)

Basic Idea:
Scale the Chamfer Distance (CD) calculation to all 10 evaluation categories of the thesis.
Calculate full N x N distance matrices for each category to identify geometric medoids and prune outliers ("Long Tail").

Questions:
1. Can we efficiently compute full distance matrices for large categories (e.g. Chairs with ~6700 models)?
2. Which categories show the largest geometric variance?
3. Create the 'clean_pool' for subsequent EMD subsampling.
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

from src.metrics.geometric import chamfer_distance_torch

# --- Configuration ---
CATEGORIES = {
    "03001627": "Chair",        # Finished
    "04256520": "Sofa",         # Finished
    "04379243": "Table",        # Finished
    "02828884": "Bench",        # Finished
    "02691156": "Airplane",     # Finished
    "02958343": "Car",          # Finished
    "04530566": "Watercraft",   # Finished
    "04090263": "Rifle",        # Finished
    "03636649": "Lamp",         # Finished
    "03467517": "Guitar"        # Finished
}

NUM_POINTS = 4096
COMPUTE_BATCH_SIZE = 128
OUTLIER_PERCENTAGE = 0.10

script_dir = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = Path(os.path.join(script_dir, '..', 'data', 'ShapeNet_4096_FPS'))
OUTPUT_BASE_DIR = Path(os.path.join(script_dir, '..', 'results', '32'))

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
    
    print(f"  Computing {metric_name} Matrix ({n_samples}x{n_samples})")
    t0 = time.time()
    
    for i in tqdm(range(n_samples), desc=f"  {metric_name} Outer Loop", leave=False):
        # OPTIMIZATION 1: Exploit symmetry. Only compute for j >= i
        for j in range(i, n_samples, COMPUTE_BATCH_SIZE):
            j_end = min(j + COMPUTE_BATCH_SIZE, n_samples)
            
            # OPTIMIZATION 2: Move to GPU only when needed
            batch_b = clouds_tensor[j:j_end].to(device)
            real_batch_len = batch_b.shape[0]
            
            batch_a = clouds_tensor[i].unsqueeze(0).expand(real_batch_len, -1, -1).to(device)
            
            with torch.no_grad():
                try:
                    dists = metric_func(batch_a, batch_b)
                    dists_np = dists.cpu().numpy()
                    
                    # Fill both upper and lower triangles of the symmetric matrix
                    matrix[i, j:j_end] = dists_np
                    matrix[j:j_end, i] = dists_np
                    
                    # OPTIMIZATION 3: Free memory immediately to prevent fragmentation
                    del dists, batch_a, batch_b
                    
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print(f"\n  [WARN] OOM in batch {j}-{j_end}. Retrying individually...")
                        torch.cuda.empty_cache()
                        for k in range(real_batch_len):
                            s_a = clouds_tensor[i:i+1].to(device)
                            s_b = clouds_tensor[j+k:j+k+1].to(device)
                            try:
                                dist = metric_func(s_a, s_b)
                                dist_np = dist.cpu().numpy()[0]
                                matrix[i, j+k] = dist_np
                                matrix[j+k, i] = dist_np
                                del dist, s_a, s_b
                            except RuntimeError as e2:
                                print(f"  Fatal OOM: {e2}")
                                raise e2
                    else:
                        raise e
        
        # Periodically clear cache to prevent fragmentation over long runs
        if i % 100 == 0:
            torch.cuda.empty_cache()
            
    t_total = time.time() - t0
    print(f"  {metric_name} computation took {t_total:.2f}s ({n_samples**2 / t_total:.2f} pairs/s)")
    return matrix, t_total

def plot_histogram(dists, cutoff, category_name, output_path):
    plt.figure(figsize=(10, 6))
    plt.hist(dists, bins=100, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(cutoff, color='red', linestyle='dashed', linewidth=2, label=f'Outlier Cutoff ({OUTLIER_PERCENTAGE*100}%)')
    plt.title(f"Distribution of Chamfer Distances to Medoid ({category_name})")
    plt.xlabel("Chamfer Distance")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(axis='y', alpha=0.75)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def process_category(cat_id, cat_name):
    print(f"\n{'='*60}")
    print(f"Processing Category: {cat_name} ({cat_id})")
    print(f"{'='*60}")
    
    output_dir = OUTPUT_BASE_DIR / cat_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Data
    filepaths, model_ids = get_all_models(cat_id)
    if not filepaths:
        print(f"  Skipping {cat_name} - No data found.")
        return
        
    data_list = []
    for f in tqdm(filepaths, desc="  Loading point clouds", leave=False):
        pc = np.load(f)
        if pc.shape[0] > NUM_POINTS:
            pc = pc[:NUM_POINTS, :]
        data_list.append(pc)
        
    # OPTIMIZATION: Keep the main tensor on CPU to save VRAM
    all_clouds = torch.tensor(np.array(data_list), dtype=torch.float32)
    n_total = len(data_list)
    print(f"  Loaded {n_total} models. Tensor shape: {all_clouds.shape}")
    
    # 2. Compute CD Matrix
    cd_matrix, cd_time = compute_distance_matrix(all_clouds, chamfer_distance_torch, "Chamfer Distance")
    
    # 3. Find Medoid
    cd_sum_dists = cd_matrix.sum(axis=1)
    cd_medoid_idx = int(np.argmin(cd_sum_dists))
    cd_medoid_id = model_ids[cd_medoid_idx]
    print(f"  CD Medoid Index: {cd_medoid_idx} (ID: {cd_medoid_id})")
    
    # 4. Sort & Split
    cd_dists_to_medoid = cd_matrix[cd_medoid_idx, :]
    sorted_indices = np.argsort(cd_dists_to_medoid)
    
    num_outliers = int(n_total * OUTLIER_PERCENTAGE)
    outlier_indices = sorted_indices[-num_outliers:]
    clean_indices = sorted_indices[:-num_outliers]
    
    outlier_ids = [model_ids[i] for i in outlier_indices]
    clean_ids = [model_ids[i] for i in clean_indices]
    
    cutoff_dist = cd_dists_to_medoid[sorted_indices[-num_outliers]]
    
    print(f"  Identified {num_outliers} outliers (Cutoff distance: {cutoff_dist:.4f})")
    print(f"  Remaining clean models: {len(clean_indices)}")
    
    # 5. Plotting
    plot_histogram(cd_dists_to_medoid, cutoff_dist, cat_name, output_dir / "cd_histogram.png")
    
    # 6. Saving Artifacts
    print(f"  Saving artifacts to {output_dir}...")
    np.save(output_dir / "cd_matrix.npy", cd_matrix)
    
    with open(output_dir / "model_ids.json", "w") as f:
        json.dump(model_ids, f, indent=4)
        
    with open(output_dir / "outliers.json", "w") as f:
        json.dump(outlier_ids, f, indent=4)
        
    with open(output_dir / "clean_pool.json", "w") as f:
        json.dump(clean_ids, f, indent=4)
        
    medoid_info = {
        "category_id": cat_id,
        "category_name": cat_name,
        "total_models": n_total,
        "medoid_id": cd_medoid_id,
        "medoid_index": cd_medoid_idx,
        "cutoff_distance": float(cutoff_dist),
        "num_outliers": num_outliers,
        "num_clean": len(clean_indices),
        "compute_time_seconds": cd_time
    }
    
    with open(output_dir / "medoid_info.json", "w") as f:
        json.dump(medoid_info, f, indent=4)
        
    print(f"  Successfully processed {cat_name}.")

def main():
    if not torch.cuda.is_available():
        print("WARNING: CUDA not found. This script requires a GPU.")
        return

    torch.set_grad_enabled(False)
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Starting Batch CD Pruning for {len(CATEGORIES)} categories...")
    
    for cat_id, cat_name in CATEGORIES.items():
        try:
            process_category(cat_id, cat_name)
        except Exception as e:
            print(f"\n[ERROR] Failed to process category {cat_name} ({cat_id}): {e}")
            print("Continuing with the next category...")
            
    print("\n" + "="*60)
    print("Batch CD Pruning Complete!")
    print("="*60)

if __name__ == "__main__":
    main()