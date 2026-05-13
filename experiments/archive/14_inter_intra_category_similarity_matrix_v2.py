# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 14: Comprehensive Similarity Matrix (v2)

Description:
Computes pairwise similarity/distance matrices for multiple categories using ALL available metrics.
- Geometric Metrics: Chamfer, EMD, Hausdorff, APML
- ML Metrics: PointNet Learning-Based Similarity

Parameters:
- Categories: Chairs, Buses, Tables, Motorcycles
- Models per Category: 10
- Points per Cloud: 8192
- Visualization: Heatmap per metric

Output:
Saves matrices (.csv) and heatmaps (.png) to results/14/
"""

import sys
import os
import matplotlib
# Fix for "qt.qpa.plugin" error on headless linux
matplotlib.use('Agg') 
import numpy as np
import pandas as pd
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

from src.config import SHAPENET_ROOT
from src.data_loader import load_mesh
from src.sampling import uniform_sampling
from src.metrics.geometric import METRIC_REGISTRY
from src.models import PointNetSimilarity

# --- Configuration ---
CATEGORIES = {
    "Chairs": "03001627",
    "Buses": "02924116",
    "Tables": "04379243",
    "Motorcycles": "03790512"
}
NUM_MODELS = 10
NUM_POINTS = 8192
script_dir = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '14'))

# Map of metric key -> Display Name
METRIC_NAMES = {
    "chamfer": "Chamfer Distance (Lower is Better)",
    "emd": "Earth Mover's Distance (Lower is Better)",
    "hausdorff": "Hausdorff Distance (Lower is Better)",
    "apml": "APML (Lower is Better)",
    "pointnet_cosine": "PointNet Cosine Similarity (Higher is Better)",
    "pointnet_cosine_dist": "PointNet Cosine Distance (Lower is Better)"
}
# ---------------------

def get_models_from_category(synset_id, num_models):
    """
    Locates and returns a list of paths to model_normalized.obj for a given synset ID.
    """
    if SHAPENET_ROOT is None:
        raise FileNotFoundError("ShapeNet folder not found on this machine!")

    category_path = SHAPENET_ROOT / synset_id 
    if not category_path.exists():
         category_path = SHAPENET_ROOT / synset_id / synset_id
    
    if not category_path.exists():
        print(f"Warning: Category path {category_path} does not exist.")
        return []

    found_paths = []
    # Walk to find obj files
    for root, dirs, files in os.walk(category_path):
        for file in files:
            if file.endswith('.obj') or file.endswith('.ply'):
                found_paths.append(Path(root) / file)
                if len(found_paths) >= num_models:
                    return found_paths
    
    return found_paths

def plot_heatmap(df, title, filename):
    fig, ax = plt.subplots(figsize=FIGSIZE["matrix"])
    
    # Use viridis colormap for distance/similarity matrices per thesis style
    sns.heatmap(df, annot=False, cmap=CMAPS["distance_matrix"], ax=ax, 
                cbar_kws={"label": "Distance"})
    
    ax.set_title(title, fontsize=14, pad=12)
    
    # Draw separators for categories (white lines between categories)
    labels = df.index
    change_points = []
    current_cat = labels[0].split('_')[0]
    for i, label in enumerate(labels):
        cat = label.split('_')[0]
        if cat != current_cat:
            change_points.append(i)
            current_cat = cat
            
    for p in change_points:
        ax.axhline(p, color='white', linewidth=2.5)
        ax.axvline(p, color='white', linewidth=2.5)
        
    fig.tight_layout()
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Initialize Metrics
    print("Initializing PointNet Model...")
    try:
        pn_metric = PointNetSimilarity(model_path="models/best_model_pointnet2_cls_ssg.pth")
    except Exception as e:
        print(f"Failed to load PointNet: {e}")
        pn_metric = None

    # 2. Load and Sample Data
    point_clouds = {} # name -> np.array (N, 3)
    pn_features = {}  # name -> np.array (1024,)
    names = []
    
    print(f"Loading {NUM_MODELS} models from {len(CATEGORIES)} categories...")
    
    for cat_name, synset_id in CATEGORIES.items():
        paths = get_models_from_category(synset_id, NUM_MODELS)
        print(f"  {cat_name}: Found {len(paths)} models")
        
        for i, path in enumerate(paths):
            key = f"{cat_name}_{i+1:02d}"
            try:
                mesh = load_mesh(path)
                points = uniform_sampling(mesh, n_points=NUM_POINTS)
                point_clouds[key] = points
                names.append(key)
                
                # Precompute PointNet features if available
                if pn_metric:
                    # Note: PointNet might downsample internally via FPS layers
                    feat = pn_metric.get_features(points)
                    pn_features[key] = feat
                    
            except Exception as e:
                print(f"    Error loading {path}: {e}")

    n_samples = len(names)
    print(f"\nSuccessfully loaded {n_samples} total models.")
    
    # 3. Compute Matrices
    
    # --- Geometric Metrics ---
    for metric_name, metric_fn in METRIC_REGISTRY.items():
        print(f"\nComputing {METRIC_NAMES.get(metric_name, metric_name)}...")
        matrix = np.zeros((n_samples, n_samples))
        
        # Using tqdm for progress
        pbar = tqdm(total=n_samples * n_samples // 2)
        
        for i in range(n_samples):
            for j in range(i, n_samples): # Upper triangle + diagonal
                name_a = names[i]
                name_b = names[j]
                
                pc_a = point_clouds[name_a]
                pc_b = point_clouds[name_b]
                
                # Some metrics are not symmetric (Hausdorff can be, we use symmetric version usually)
                try:
                    # Special handling for slow metrics
                    if (metric_name == 'emd' or metric_name == 'apml') and len(pc_a) > 1024:
                        # Downsample for EMD/APML speed
                        indices_a = np.random.choice(len(pc_a), 1024, replace=False)
                        indices_b = np.random.choice(len(pc_b), 1024, replace=False)
                        # Ensure contiguous arrays (C-style) for C++ bindings if needed
                        pc_a_downc = np.ascontiguousarray(pc_a[indices_a])
                        pc_b_downc = np.ascontiguousarray(pc_b[indices_b])
                        val = metric_fn(pc_a_downc, pc_b_downc)
                        if np.isnan(val):
                            print(f"Warning: {metric_name} returned NaN for {name_a}-{name_b}")
                    else:
                         val = metric_fn(pc_a, pc_b)
                except Exception as e:
                    print(f"Error computing {metric_name} for {name_a}-{name_b}: {e}")
                    val = np.nan
                    
                matrix[i, j] = val
                matrix[j, i] = val # Assume symmetric for visualization
                
                pbar.update(1)
        pbar.close()
        
        # Save and Plot
        df = pd.DataFrame(matrix, index=names, columns=names)
        df.to_csv(OUTPUT_DIR / f"14_matrix_{metric_name}.csv")
        plot_heatmap(df, METRIC_NAMES.get(metric_name, metric_name), 
                     OUTPUT_DIR / f"14_heatmap_{metric_name}.png")

    # --- PointNet Metric (Cosine Similarity) ---
    if pn_features:
        print(f"\nComputing {METRIC_NAMES['pointnet_cosine']}...")
        
        # Stack features: (N_samples, 1024)
        feature_stack = np.array([pn_features[name] for name in names]) 
        
        # Normalize
        norms = np.linalg.norm(feature_stack, axis=1, keepdims=True)
        # Avoid div by zero
        norms[norms == 0] = 1
        feature_stack_norm = feature_stack / norms
        
        # Cosine Similarity is simply dot product of normalized vectors
        sim_matrix = np.dot(feature_stack_norm, feature_stack_norm.T)
        
        df_sim = pd.DataFrame(sim_matrix, index=names, columns=names)
        df_sim.to_csv(OUTPUT_DIR / "14_matrix_pointnet_cosine.csv")
        plot_heatmap(df_sim, METRIC_NAMES['pointnet_cosine'], 
                     OUTPUT_DIR / "14_heatmap_pointnet_cosine.png")
        
        # Also compute Cosine Distance (1 - Sim) for comparison with Geometric metrics
        dist_matrix = 1.0 - sim_matrix
        df_dist = pd.DataFrame(dist_matrix, index=names, columns=names)
        df_dist.to_csv(OUTPUT_DIR / "14_matrix_pointnet_cosine_dist.csv")
        plot_heatmap(df_dist, METRIC_NAMES['pointnet_cosine_dist'], 
                     OUTPUT_DIR / "14_heatmap_pointnet_cosine_dist.png")

    print(f"\nDone! Results saved in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
