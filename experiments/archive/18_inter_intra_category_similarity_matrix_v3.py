# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 18: Inter/Intra Category Similarity Matrix V3 (Parallel & Cached)

Description:
Computes pairwise similarity/distance matrices like Exp 14 but optimized:
1.  Uses PRECOMPUTED .npy point clouds from 'data/ShapeNet_8192_point_samples' (Fast Loading)
2.  Parallelizes Geometric Metric calculations (ProcessPoolExecutor)
3.  Batches PointNet feature extraction (Fast Inference)

Parameters:
- Categories: Chairs, Buses, Tables, Motorcycles
- Models per Category: 10
- Points per Cloud: 8192 (Loaded from Cache)
- Parallel Workers: CPU Count

Output:
Saves matrices (.csv) and heatmaps (.png) to results/18/
"""

import sys
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Fix for headless WSL/Linux environments
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Apply thesis style
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from thesis_style import apply_thesis_style, CMAPS, FIGSIZE
apply_thesis_style()

from src.config import SHAPENET_ROOT
from src.metrics.geometric import METRIC_REGISTRY

# Note: We import PointNet only when needed to avoid CUDA initialization before multiprocessing
# from src.models import PointNetSimilarity

# --- Configuration ---
CATEGORIES = {
    "Chairs": "03001627",
    "Buses": "02924116",
    "Tables": "04379243",
    "Motorcycles": "03790512"
}
NUM_MODELS = 10
# We use the precomputed samples which are 8192 points
script_dir = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = Path(os.path.join(script_dir, '..', 'data', 'ShapeNet_8192_point_samples'))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '18'))
MAX_WORKERS = max(1, os.cpu_count() - 2) # Leave some room

# Map of metric key -> Display Name
METRIC_NAMES = {
    "chamfer": "Chamfer Distance (Lower is Better)",
    "emd": "Earth Mover's Distance (Lower is Better)",
    "hausdorff": "Hausdorff Distance (Lower is Better)",
    "apml": "APML (Lower is Better)",
    "pointnet_cosine": "PointNet Cosine Similarity (Higher is Better)",
}
# ---------------------

def get_cached_models(synset_id, num_models):
    """
    Locates .npy files for the category in the cache directory.
    """
    category_path = CACHE_ROOT / synset_id
    if not category_path.exists():
        print(f"Warning: Cache path {category_path} does not exist. Run Exp 16 first.")
        return []
    
    found = []
    for f in sorted(os.listdir(category_path)):
        if f.endswith('.npy'):
            found.append(category_path / f)
            if len(found) >= num_models:
                break
    return found

def task_compute_metric(args):
    """
    Worker function for parallel metric computation.
    Args: (metric_name, pc_a, pc_b, index_i, index_j)
    """
    metric_name, pc_a, pc_b, i, j = args
    
    try:
        func = METRIC_REGISTRY[metric_name]
        
        # Optimization: Downsample for very slow metrics inside the worker
        # EMD and APML are significantly slower O(N^2) or O(N^3)
        loop_pc_a = pc_a
        loop_pc_b = pc_b
        
        if metric_name in ['emd', 'apml'] and len(pc_a) > 2048:
            # Deterministic downsample for consistency
            idx = np.linspace(0, len(pc_a)-1, 2048).astype(int)
            loop_pc_a = pc_a[idx]
            loop_pc_b = pc_b[idx]
            
        val = func(loop_pc_a, loop_pc_b)
        return i, j, val
    except Exception as e:
        return i, j, np.nan

def plot_heatmap(df, title, filename):
    fig, ax = plt.subplots(figsize=FIGSIZE["matrix"])
    sns.heatmap(df, annot=False, cmap=CMAPS["distance_matrix"], ax=ax,
                cbar_kws={"label": "Distance"})
    ax.set_title(title, fontsize=14, pad=12)
    
    # Draw separators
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
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start_all = time.time()
    
    # 1. Load Data
    print("--- Loading Precomputed Point Clouds ---")
    point_clouds = {} # name -> np.array
    names = []
    
    for cat_name, synset_id in CATEGORIES.items():
        paths = get_cached_models(synset_id, NUM_MODELS)
        print(f"  {cat_name}: Found {len(paths)} cached models")
        
        for i, path in enumerate(paths):
            key = f"{cat_name}_{i+1:02d}"
            try:
                pc = np.load(path).astype(np.float32)
                point_clouds[key] = pc
                names.append(key)
            except Exception as e:
                print(f"    Error loading {path}: {e}")
                
    n_samples = len(names)
    print(f"Loaded {n_samples} total models.")
    
    # 2. Geometric Metrics (Parallel)
    # We do this BEFORE PointNet to avoid CUDA fork issues
    
    for metric_name in ['chamfer', 'hausdorff', 'emd', 'apml']:
        if metric_name not in METRIC_REGISTRY: 
            continue
            
        print(f"\n--- Computing {metric_name} (Parallel) ---")
        matrix = np.zeros((n_samples, n_samples))
        
        # Prepare tasks (upper triangle)
        tasks = []
        for i in range(n_samples):
            for j in range(i, n_samples):
                # Pass data copies (fork handles COW efficiently)
                tasks.append((metric_name, point_clouds[names[i]], point_clouds[names[j]], i, j))
        
        print(f"  Queueing {len(tasks)} pair calculations on {MAX_WORKERS} workers...")
        
        results_collected = 0
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Map returns iterator, but as_completed allows progress bar
            futures = [executor.submit(task_compute_metric, t) for t in tasks]
            
            for f in tqdm(as_completed(futures), total=len(futures)):
                i, j, val = f.result()
                matrix[i, j] = val
                matrix[j, i] = val # Symmetric assuming metric is symmetric or we take it as such
                results_collected += 1
                
        # Save
        df = pd.DataFrame(matrix, index=names, columns=names)
        df.to_csv(OUTPUT_DIR / f"18_matrix_{metric_name}.csv")
        plot_heatmap(df, METRIC_NAMES[metric_name], OUTPUT_DIR / f"18_heatmap_{metric_name}.png")

    # 3. PointNet Metric (Sequential/Batched)
    print("\n--- Computing PointNet Similarity ---")
    try:
        # Import here to trigger CUDA init safe-ly
        from src.models import PointNetSimilarity
        pn_metric = PointNetSimilarity(model_path="models/best_model_pointnet2_cls_ssg.pth")
        
        # Extract features
        print("  Extracting features...")
        features = {}
        for name in tqdm(names):
            # PointNet expects (N,3)
            pc = point_clouds[name]
            feat = pn_metric.get_features(pc) # Returns Numpy array (1, 1024) usually
            features[name] = feat.flatten()
            
        # Compute Cosine Similarity Matrix
        print("  Calculating Cosine Matrix...")
        pn_matrix = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(i, n_samples):
                # Cosine Sim: (A . B) / (|A|*|B|)
                vec_a = features[names[i]]
                vec_b = features[names[j]]
                
                norm_a = np.linalg.norm(vec_a)
                norm_b = np.linalg.norm(vec_b)
                
                if norm_a == 0 or norm_b == 0:
                    sim = 0
                else:
                    sim = np.dot(vec_a, vec_b) / (norm_a * norm_b)
                    
                pn_matrix[i, j] = sim
                pn_matrix[j, i] = sim
                
        df_pn = pd.DataFrame(pn_matrix, index=names, columns=names)
        df_pn.to_csv(OUTPUT_DIR / "18_matrix_pointnet_cosine.csv")
        plot_heatmap(df_pn, METRIC_NAMES["pointnet_cosine"], OUTPUT_DIR / "18_heatmap_pointnet_cosine.png")
        
    except Exception as e:
        print(f"PointNet Failed: {e}")
        import traceback
        traceback.print_exc()

    print(f"\nTotal Experiment Time: {time.time() - t_start_all:.2f}s")
    print("Done.")

if __name__ == "__main__":
    main()