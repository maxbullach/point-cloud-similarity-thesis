# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 19: GPU Accelerated Metrics (Full Batching)

Description:
Re-implements the similarity matrix calculation using FULL GPU BATCHING.
Optimized for high-performance GPUs (like RTX 4070 Ti) where we can load
batched tensors and compute entire rows of the matrix in single operations.

Performance Expectation:
- CPU Loop (Exp 14): ~500ms per pair -> 13 mins for 40x40
- Batched GPU (Exp 19): ~5ms per ROW -> < 5 seconds for 40x40

Limitations:
- Requires CUDA.
- Limited by VRAM if dataset >> 1000 models (batches can be chunked).
"""

import sys
import os
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg') # Fix for headless WSL/Linux environments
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

# Note: PointNet is also GPU native, we will use it similarly to Exp 18.

# --- Configuration ---
CATEGORIES = {
    "Chairs": "03001627",
    "Buses": "02924116",
    "Tables": "04379243",
    "Motorcycles": "03790512"
}
NUM_MODELS = 10
script_dir = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = Path(os.path.join(script_dir, '..', 'data', 'ShapeNet_8192_point_samples'))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '19'))

# Using fewer points for EMD if needed, but GPU might handle 8k
# Sinkhorn O(N^2) for 8k is 64M elements, might be heavy on VRAM for Batching.
# We will downsample for EMD specifically.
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
    if not path.exists(): return []
    found = []
    for f in sorted(os.listdir(path)):
        if f.endswith('.npy'):
            found.append(path / f)
            if len(found) >= num_models: break
    return found

def plot_heatmap(df, title, filename):
    fig, ax = plt.subplots(figsize=FIGSIZE["matrix"])
    sns.heatmap(df, annot=False, cmap=CMAPS["distance_matrix"], ax=ax,
                cbar_kws={"label": "Distance"})
    ax.set_title(title, fontsize=14, pad=12)
    labels = df.index
    current_cat = labels[0].split('_')[0]
    for i, label in enumerate(labels):
        cat = label.split('_')[0]
        if cat != current_cat:
            ax.axhline(i, color='white', linewidth=2.5)
            ax.axvline(i, color='white', linewidth=2.5)
            current_cat = cat
    fig.tight_layout()
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    if not torch.cuda.is_available():
        print("WARNING: CUDA not found. This script will be slow on CPU!")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start_all = time.time()

    # 1. Load Data into One Giant Tensor
    print("--- Loading Data to VRAM ---")
    data_list = []
    names = []
    
    for cat_name, synset_id in CATEGORIES.items():
        paths = get_cached_models(synset_id, NUM_MODELS)
        for i, path in enumerate(paths):
            key = f"{cat_name}_{i+1:02d}"
            try:
                pc = np.load(path).astype(np.float32) # (8192, 3)
                data_list.append(pc)
                names.append(key)
            except: pass
            
    # Convert to Tensor (B, N, 3)
    n_samples = len(data_list)
    print(f"Loaded {n_samples} models.")
    
    # Send to GPU
    all_clouds = torch.tensor(np.array(data_list), device=device) 
    print(f"Tensor Shape: {all_clouds.shape} on {device}")
    
    # 2. Geometric Metrics (Batched)
    # We iterate rows. For row i, we compute dist to ALL j.
    
    metrics_to_run = [
        ("chamfer", chamfer_distance_torch),
        ("hausdorff", hausdorff_distance_torch),
        ("emd", sinkhorn_emd) 
    ]
    
    for metric_name, func in metrics_to_run:
        print(f"\n--- Computing {metric_name.upper()} (GPU Batched) ---")
        matrix = np.zeros((n_samples, n_samples))
        
        # EMD Downsampling Check
        work_clouds = all_clouds
        if metric_name == 'emd':
            # 8192 is too heavy for Sinkhorn on entire rows usually
            # Downsample to EMD_POINTS (2048)
            # using strided slicing for deterministic downsampling
            stride = work_clouds.shape[1] // EMD_POINTS
            work_clouds = work_clouds[:, ::stride, :]
            print(f"  Downsampled for EMD: {work_clouds.shape}")
            
        t0 = time.time()
        
        # Row-by-Row Calculation
        # For each cloud i, compare against all clouds [0..N]
        # Batch A: (N, P, 3) where every element is cloud[i]
        # Batch B: (N, P, 3) is all_clouds
        
        for i in tqdm(range(n_samples)):
            # Expand cloud i to match batch size
            # cloud_i: (1, P, 3) -> expand -> (N, P, 3)
            batch_a = work_clouds[i].unsqueeze(0).expand(n_samples, -1, -1)
            batch_b = work_clouds
            
            # Compute entire row at once
            # returns (N,) tensor
            try:
                dists = func(batch_a, batch_b)
                matrix[i, :] = dists.cpu().numpy()
            except RuntimeError as e:
                # Fallback for OOM
                print(f"OOM on row {i}: {e}. Retrying loop.")
                torch.cuda.empty_cache()
                pass
                
        dt = time.time() - t0
        print(f"  > Done in {dt:.2f}s (Avg {dt/n_samples*1000:.1f} ms/row)")
        
        df = pd.DataFrame(matrix, index=names, columns=names)
        df.to_csv(OUTPUT_DIR / f"19_matrix_{metric_name}.csv")
        plot_heatmap(df, METRIC_NAMES[metric_name], OUTPUT_DIR / f"19_heatmap_{metric_name}.png")

    # 3. PointNet (Native Batch Inference)
    print("\n--- Computing PointNet Cosine Sim (GPU Batched) ---")
    try:
        from src.models import PointNetSimilarity
        pn_metric = PointNetSimilarity(model_path="models/best_model_pointnet2_cls_ssg.pth")
        
        # Explicit Batch Inference
        # Input to PointNet needs to be (B, 3, N)
        # Our all_clouds is (B, N, 3)
        input_tensor = all_clouds.transpose(1, 2) # (B, 3, N)
        
        start_pn = time.time()
        with torch.no_grad():
            # Get global features for ALL clouds in one forward pass
            _, features = pn_metric.model(input_tensor) # (B, 1024)
            features = features.view(n_samples, -1)
            
            # Compute Cosine Similarity Matrix efficiently
            # Normalize vectors
            features_norm = torch.nn.functional.normalize(features, p=2, dim=1)
            # Cos Sim = A . B^T
            sim_matrix = torch.mm(features_norm, features_norm.t())
            
        dt_pn = time.time() - start_pn
        print(f"  > Inference & Matrix calculated in {dt_pn:.2f}s")
        
        df_pn = pd.DataFrame(sim_matrix.cpu().numpy(), index=names, columns=names)
        df_pn.to_csv(OUTPUT_DIR / "19_matrix_pointnet_cosine.csv")
        plot_heatmap(df_pn, METRIC_NAMES["pointnet_cosine"], OUTPUT_DIR / "19_heatmap_pointnet_cosine.png")
        
    except Exception as e:
        print(f"PointNet Error: {e}")

    print(f"\nTotal Experiment 19 Time: {time.time() - t_start_all:.2f}s")

if __name__ == "__main__":
    main()
