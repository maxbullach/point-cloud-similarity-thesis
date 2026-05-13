# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 28: All Metrics Test (Full 4096 FPS Dataset)

Description:
Replicates the batched approach of Experiment 20 but uses the newly precomputed
ShapeNet_4096_FPS dataset (no downsampling for any metric).
Tests ALL metrics: 
- Geometric: Chamfer, Hausdorff, Sinkhorn EMD, APML
- Learning: PointNet, PointTransformer

Outputs:
- Similarity Matrices (CSV + Heatmap)
- Timing Statistics (it/s)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.metrics.geometric import (
    chamfer_distance_torch, 
    hausdorff_distance_torch, 
    sinkhorn_emd,
    apml_torch
)

from src.models import PointNetSimilarity, PointTransformerEmbedding

# --- Configuration ---
CATEGORIES = {
    "Chairs": "03001627",
    "Buses": "02924116",
    "Tables": "04379243",
    "Motorcycles": "03790512"
}

NUM_MODELS = 25  # Total = 100 models
script_dir = os.path.dirname(os.path.abspath(__file__))
# New dataset location
CACHE_ROOT = Path(os.path.join(script_dir, '..', 'data', 'ShapeNet_4096_FPS'))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '28'))

# Batch size controls VRAM usage.
# 4096 points is less than 8192, so we can likely increase batch size or keep it safe.
# Keeping 32 as safe default.
COMPUTE_BATCH_SIZE = 32 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ---------------------

def get_cached_models(synset_id, num_models):
    path = CACHE_ROOT / synset_id
    if not path.exists(): 
        print(f"Warning: Cache path {path} not found.")
        return []
        
    found = []
    # Sort to ensure consistent order
    for f in sorted(os.listdir(path)):
        if f.endswith('.npy'):
            found.append(path / f)
            if len(found) >= num_models:
                break
    return found

def plot_heatmap(df, title, filename):
    plt.figure(figsize=(12, 10))
    sns.heatmap(df, annot=False, cmap='viridis')
    plt.title(title)
    
    # Draw separators
    labels = df.index
    current_cat = labels[0].split('_')[0]
    for i, label in enumerate(labels):
        new_cat = label.split('_')[0]
        if new_cat != current_cat:
            plt.axhline(i, color='white', linewidth=1)
            plt.axvline(i, color='white', linewidth=1)
            current_cat = new_cat
            
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename)
    plt.close()

def main():
    if not torch.cuda.is_available():
        print("WARNING: CUDA not found.")

    torch.set_grad_enabled(False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    stats_file = OUTPUT_DIR / "timing_stats.txt"
    with open(stats_file, 'w') as f:
        f.write("Experiment 28 Timing Statistics\n")
        f.write("===============================\n")

    # 1. Load Data
    print("--- Loading Data (4096 FPS) ---")
    data_list = []
    names = []
    
    for cat_name, synset_id in CATEGORIES.items():
        files = get_cached_models(synset_id, NUM_MODELS)
        print(f"  {cat_name}: {len(files)} models")
        for idx, f in enumerate(files):
            pc = np.load(f)
            # Ensure shape is correct (sometimes could be mismatched if bugs)
            if pc.shape[0] != 4096:
                print(f"Warning: {f.name} has shape {pc.shape}. Resampling/Slicing.")
                if pc.shape[0] > 4096:
                    pc = pc[:4096]
                else:
                    # Pad
                    diff = 4096 - pc.shape[0]
                    pad = pc[np.random.choice(pc.shape[0], diff)]
                    pc = np.concatenate([pc, pad], axis=0)
                    
            data_list.append(pc)
            names.append(f"{cat_name}_{idx+1:02d}")
            
    if not data_list:
        print("No data loaded. Check cache path.")
        return

    n_samples = len(data_list)
    # Convert to Tensor (N, 4096, 3)
    all_clouds = torch.tensor(np.array(data_list), device=device) 
    print(f"Loaded {n_samples} models. Tensor: {all_clouds.shape}")

    # Helper for geometric loop
    def run_geometric_metric(info_name, func, filename_prefix):
        print(f"\n--- Computing {info_name} ---")
        t0 = time.time()
        
        matrix = np.zeros((n_samples, n_samples))
        
        # Outer Loop
        for i in tqdm(range(n_samples), desc=info_name):
            # Inner Loop Batches
            for j in range(0, n_samples, COMPUTE_BATCH_SIZE):
                j_end = min(j + COMPUTE_BATCH_SIZE, n_samples)
                
                batch_b = all_clouds[j:j_end] # (B, P, 3)
                real_batch_len = batch_b.shape[0]
                
                # Expand source
                batch_a = all_clouds[i].unsqueeze(0).expand(real_batch_len, -1, -1) # (B, P, 3)
                
                try:
                    dists = func(batch_a, batch_b)
                    matrix[i, j:j_end] = dists.cpu().numpy()
                except Exception as e:
                    print(f"Error in batch {j}: {e}")
                    # Fallback to zero or NaN
                    matrix[i, j:j_end] = np.nan

        t1 = time.time()
        duration = t1 - t0
        total_pairs = n_samples * n_samples
        it_s = total_pairs / duration
        print(f"  Time: {duration:.2f}s | Speed: {it_s:.2f} pairs/s")
        
        with open(stats_file, 'a') as f:
            f.write(f"{info_name}: {duration:.2f}s ({it_s:.2f} pairs/s)\n")
            
        # Save
        df = pd.DataFrame(matrix, index=names, columns=names)
        df.to_csv(OUTPUT_DIR / f"{filename_prefix}.csv")
        plot_heatmap(df, info_name, f"{filename_prefix}_heatmap.png")


    # 2. Geometric Metrics
    run_geometric_metric("Chamfer Distance", chamfer_distance_torch, "chamfer_distance")
    run_geometric_metric("Hausdorff Distance", hausdorff_distance_torch, "hausdorff_distance")
    run_geometric_metric("Sinkhorn EMD", sinkhorn_emd, "emd_distance")
    run_geometric_metric("APML", apml_torch, "apml_distance")

    # 3. Learning Metrics
    
    # 3A. PointNet
    print("\n--- Computing PointNet Cosine Distance ---")
    t0 = time.time()
    try:
        # Use optimized batch processing directly from the class
        pn_inst = PointNetSimilarity()
        
        # Returns dist matrix directly (1 - Sim)
        dist_matrix = pn_inst.compute_distance_matrix(all_clouds, batch_size=COMPUTE_BATCH_SIZE)
        
        t1 = time.time()
        duration = t1 - t0
        it_s = (n_samples * n_samples) / duration
        
        print(f"  Time: {duration:.2f}s | Speed: {it_s:.2f} pairs/s")
        with open(stats_file, 'a') as f:
            f.write(f"PointNet: {duration:.2f}s ({it_s:.2f} pairs/s)\n")
            
        df = pd.DataFrame(dist_matrix, index=names, columns=names)
        df.to_csv(OUTPUT_DIR / "pointnet_distance.csv")
        plot_heatmap(df, "PointNet Distance (Lower is Better)", "pointnet_heatmap.png")

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"PointNet failed: {e}")

    # 3B. Point Transformer
    print("\n--- Computing PointTransformer Cosine Distance ---")
    t0 = time.time()
    try:
        # Initialize
        pt_model = PointTransformerEmbedding(
            input_dim=3,
            embed_dim=1024,
            num_layers=4,
            hidden_dim=64, # Using 64 to match typical settings
            k=16
        ).to(device)
        pt_model.eval()
        
        # Compute embeddings
        pt_embeddings = []
        # Input: (B, N, 3) - all_clouds is already this
        
        with torch.no_grad():
            # Batch size might need to be smaller for PT due to heavy graph ops?
            # Exp 20 used 32, let's try 32. 4096 points * 32 * 16 edges is fine.
            for k in tqdm(range(0, n_samples, COMPUTE_BATCH_SIZE), desc="PT Embeddings"):
                batch = all_clouds[k : k+COMPUTE_BATCH_SIZE] 
                emb = pt_model(batch)
                pt_embeddings.append(emb)
                
        pt_embeddings = torch.cat(pt_embeddings, dim=0) # (Total, 1024)
        
        # Similarity
        pt_embeddings = F.normalize(pt_embeddings, p=2, dim=1)
        pt_sim_matrix = torch.mm(pt_embeddings, pt_embeddings.t())
        
        # Distance = 1 - Similarity
        pt_dist_matrix = 1.0 - pt_sim_matrix
        pt_dist_matrix = torch.clamp(pt_dist_matrix, min=0.0, max=2.0)
        
        t1 = time.time()
        duration = t1 - t0
        it_s = (n_samples * n_samples) / duration
        
        print(f"  Time: {duration:.2f}s | Speed: {it_s:.2f} pairs/s")
        with open(stats_file, 'a') as f:
            f.write(f"PointTransformer: {duration:.2f}s ({it_s:.2f} pairs/s)\n")
            
        df = pd.DataFrame(pt_dist_matrix.cpu().numpy(), index=names, columns=names)
        df.to_csv(OUTPUT_DIR / "pointtransformer_distance.csv")
        plot_heatmap(df, "PointTransformer Distance (Lower is Better)", "pointtransformer_heatmap.png")

    except Exception as e:
        print(f"PointTransformer failed: {e}")
        import traceback
        traceback.print_exc()

    print("\nExperiment 28 Completed.")
    print(f"Results saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
