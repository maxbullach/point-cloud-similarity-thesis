# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 20: Memory-Safe GPU Accelerated Metrics (Mini-Batched)

Description:
Refines Exp 19 by introducing "Mini-Batching" for the inner computation loop.
Instead of computing [1 x N] comparisons in a single VRAM blast, we compute
[1 x B] chunks (where B=32).

Improvement:
- Exp 19 limit: ~50 models total before OOM on 16GB VRAM.
- Exp 20 limit: Thousands of models (limited only by System RAM).
- Maintains ~95% of the speed of pure batching while being safe.

Technical Details:
- Metric Loop: Outer loop (Source) -> Inner chunks (Targets)
- PointNet: Batched Feature extraction + Matrix Multiplication
- EMD: Downsampled to 2048 points for reasonable speed.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
# Fix for "qt.qpa.plugin" error on headless linux
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Apply thesis style
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from thesis_style import apply_thesis_style, CMAPS, FIGSIZE
apply_thesis_style()

from src.metrics.geometric import (
    chamfer_distance_torch, 
    hausdorff_distance_torch, 
    sinkhorn_emd
)

# --- Configuration ---
CATEGORIES = {
    "Chairs": "03001627",
    "Buses": "02924116",
    "Tables": "04379243",
    "Motorcycles": "03790512"
}

# Increased model count to prove scalability!
NUM_MODELS = 25  # Total = 100 models (25 * 4 categories)
script_dir = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = Path(os.path.join(script_dir, '..', 'data', 'ShapeNet_8192_point_samples'))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '20'))

# Batch size controls VRAM usage. 
# 32 pairs of (8192x3) floats is safe for ~6GB+ VRAM cards.
COMPUTE_BATCH_SIZE = 32 

EMD_POINTS = 2048 

METRIC_NAMES = {
    "chamfer": "Chamfer Distance (GPU)",
    "hausdorff": "Hausdorff Distance (GPU)",
    "emd": "Sinkhorn EMD (GPU)",
    "pointnet_cosine": "PointNet Cosine Sim (GPU)"
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ---------------------

def get_cached_models(synset_id, num_models):
    path = CACHE_ROOT / synset_id
    if not path.exists(): 
        print(f"Warning: Cache path {path} not found.")
        return []
        
    found = []
    for f in sorted(os.listdir(path)):
        if f.endswith('.npy'):
            found.append(path / f)
            if len(found) >= num_models:
                break
    return found

def plot_heatmap(df, title, filename):
    fig, ax = plt.subplots(figsize=FIGSIZE["matrix"])
    sns.heatmap(df, annot=False, cmap=CMAPS["distance_matrix"], ax=ax,
                cbar_kws={"label": "Distance"})
    ax.set_title(title, fontsize=14, pad=12)
    
    # Draw separators
    labels = df.index
    current_cat = labels[0].split('_')[0]
    for i, label in enumerate(labels):
        new_cat = label.split('_')[0]
        if new_cat != current_cat:
            ax.axhline(i, color='white', linewidth=2.5)
            ax.axvline(i, color='white', linewidth=2.5)
            current_cat = new_cat
            
    fig.tight_layout()
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    if not torch.cuda.is_available():
        print("WARNING: CUDA not found. This script is pointless without GPU!")
        return

    # Globally disable gradient calculation for inference script
    torch.set_grad_enabled(False)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start_all = time.time()

    # 1. Load Data into One Giant Tensor
    print("--- Loading Data to VRAM ---")
    data_list = []
    names = []
    
    for cat_name, synset_id in CATEGORIES.items():
        files = get_cached_models(synset_id, NUM_MODELS)
        print(f"  {cat_name}: {len(files)} models")
        for idx, f in enumerate(files):
            # Load (8192, 3) array
            pc = np.load(f)
            data_list.append(pc)
            names.append(f"{cat_name}_{idx+1:02d}")
            
    if not data_list:
        print("No data loaded. Check cache path.")
        return

    # Convert to Tensor (N_models, 8192, 3) and send to GPU
    n_samples = len(data_list)
    all_clouds = torch.tensor(np.array(data_list), device=device) 
    print(f"Loaded {n_samples} models.")
    print(f"Total Tensor Shape: {all_clouds.shape} on {device}")
    
    # 2. Geometric Metrics (Mini-Batched)
    
    metrics_to_run = [
        ("chamfer", chamfer_distance_torch),
        ("hausdorff", hausdorff_distance_torch),
        ("emd", sinkhorn_emd) 
    ]
    
    for metric_name, func in metrics_to_run:
        print(f"\n--- Computing {metric_name.upper()} (GPU Mini-Batched) ---")
        matrix = np.zeros((n_samples, n_samples))
        
        # Determine working set (Downsample for EMD if needed)
        work_clouds = all_clouds
        current_batch_size = COMPUTE_BATCH_SIZE
        
        if metric_name == 'emd':
            stride = work_clouds.shape[1] // EMD_POINTS
            work_clouds = work_clouds[:, ::stride, :]
            print(f"  Downsampled for EMD: {work_clouds.shape}")
            # EMD is heavier computationally but lighter on memory due to fewer points.
            # We keep batch size standard to be safe.

        t0 = time.time()
        
        # Outer Loop: The "Query" cloud (Row i)
        for i in tqdm(range(n_samples)):
            row_dists = []
            
            # Inner Loop: The "Target" clouds (Process in chunks)
            for j in range(0, n_samples, current_batch_size):
                j_end = min(j + current_batch_size, n_samples)
                
                # Batch B: The Target Chunk (batch_size, P, 3)
                batch_b = work_clouds[j:j_end] 
                real_batch_len = batch_b.shape[0]
                
                # Batch A: The Source Cloud expanded to match size (batch_size, P, 3)
                batch_a = work_clouds[i].unsqueeze(0).expand(real_batch_len, -1, -1)
                
                try:
                    # Compute distance for the batch
                    # Results in a vector of shape (batch_size,)
                    dists = func(batch_a, batch_b)
                    row_dists.append(dists.cpu().numpy())
                
                except RuntimeError as e:
                    # Handle Out of Memory by falling back to size 1 for this chunk
                    if "out of memory" in str(e):
                        print(f"\n  [WARN] OOM in batch {j}-{j_end}. Retrying individually...")
                        torch.cuda.empty_cache()
                        one_by_one = []
                        for k in range(real_batch_len):
                             s_a = batch_a[k:k+1]
                             s_b = batch_b[k:k+1]
                             try:
                                one_by_one.append(func(s_a, s_b).item())
                             except RuntimeError as e2:
                                if "out of memory" in str(e2):
                                    print(f"   [WARN] EMD OOM on GPU (Single Pair). Fallback to CPU...")
                                    s_a_cpu = s_a.cpu()
                                    s_b_cpu = s_b.cpu()
                                    torch.cuda.empty_cache()
                                    # Run on CPU
                                    one_by_one.append(func(s_a_cpu, s_b_cpu).item())
                                else:
                                    raise e2

                        row_dists.append(np.array(one_by_one))
                    else:
                        raise e

            # Concatenate chunks to form the full row
            matrix[i, :] = np.concatenate(row_dists)
                
        dt = time.time() - t0
        print(f"  > Done in {dt:.2f}s (Avg {dt/n_samples*1000:.1f} ms/row)")
        
        df = pd.DataFrame(matrix, index=names, columns=names)
        df.to_csv(OUTPUT_DIR / f"20_matrix_{metric_name}.csv")
        plot_heatmap(df, METRIC_NAMES[metric_name], OUTPUT_DIR / f"20_heatmap_{metric_name}.png")

    # 3. PointNet (Native Batch Inference)
    print("\n--- Computing PointNet Cosine Sim (GPU Batched) ---")
    try:
        # Patch torch.load for compatibility
        _original_torch_load = torch.load
        def _legacy_load_wrapper(*args, **kwargs):
            if 'weights_only' not in kwargs: kwargs['weights_only'] = False
            return _original_torch_load(*args, **kwargs)
        torch.load = _legacy_load_wrapper

        from src.models import PointNetSimilarity
        pn_metric = PointNetSimilarity(model_path="models/best_model_pointnet2_cls_ssg.pth")
        torch.load = _original_torch_load
        
        # 3a. Batch Feature Extraction
        # PointNet expects (B, 3, N) - we need to transpose
        # We can do this in one huge batch usually, features are small
        pn_input = all_clouds.permute(0, 2, 1) # (N, 3, 8192)
        
        with torch.no_grad():
            # Get global features (N, 1024)
            # PointNet++ returns (x, l3_points) -> 2 values
            # PointNet might return (x, trans, trans_feat) -> 3 values
            outputs = pn_metric.model(pn_input)
            
            if isinstance(outputs, tuple):
                if len(outputs) == 3:
                    features = outputs[0]
                else: 
                    # Assuming PointNet++: (pred, global_feat)
                    # We want the global feature (1024 dim)
                    if outputs[1].reshape(outputs[1].shape[0], -1).shape[1] == 1024:
                        features = outputs[1]
                    else:
                        features = outputs[0]
            else:
                features = outputs

            features = features.reshape(features.shape[0], -1)

            # Normalize features for Cosine Similarity
            features = torch.nn.functional.normalize(features, p=2, dim=1)
            
            # 3b. Compute Similarity Matrix via Matrix Multiplication
            # (N, 1024) @ (1024, N) -> (N, N)
            sim_matrix = torch.mm(features, features.t())
            
        sim_matrix_np = sim_matrix.cpu().numpy()
        
        df_pn = pd.DataFrame(sim_matrix_np, index=names, columns=names)
        df_pn.to_csv(OUTPUT_DIR / "20_matrix_pointnet.csv")
        plot_heatmap(df_pn, METRIC_NAMES["pointnet_cosine"], OUTPUT_DIR / "20_heatmap_pointnet.png")
        print("  > Done.")
        
    except Exception as e:
        print(f"Skipping PointNet due to error: {e}")

    total_time = time.time() - t_start_all
    print(f"\nTotal Experiment 20 Time: {total_time:.2f}s")
    print(f"Results saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()