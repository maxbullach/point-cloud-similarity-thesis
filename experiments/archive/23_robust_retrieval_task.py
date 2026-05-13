# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 23: Robust Retrieval Task (10 Queries vs Full Database)

Description:
Scales up Experiment 22 to the full dataset for selected categories.
To ensure robustness, this experiment runs 10 separate queries using 10 different
randomly selected "Chair" models.

Scope:
- Database: All Chairs (~6.7k), Tables (~8.4k), Airplanes (~4k). Total ~19k.
- Queries: 10 Random Chairs.
- Metrics: Chamfer, Hausdorff, EMD, PointNet++ (SSG).

Goal:
Generate high-confidence distribution plots showing how well each metric
separates the query category from others across multiple query instances.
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
import random
import importlib

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../models')))

# Apply thesis style
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from thesis_style import apply_thesis_style, FIGSIZE, CATEGORY_COLORS
apply_thesis_style()

from src.metrics.geometric import (
    chamfer_distance_torch, 
    hausdorff_distance_torch, 
    sinkhorn_emd,
    apml_torch
)

# --- Configuration ---
DATABASE_CATEGORIES = {
    "Chairs": "03001627",
    "Tables": "04379243",
    "Airplanes": "02691156"
}

QUERY_CATEGORY = "Chairs"
NUM_QUERIES = 10
RANDOM_SEED = 42

script_dir = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = Path(os.path.join(script_dir, '..', 'data', 'ShapeNet_8192_point_samples'))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '23'))

POINTNET_MODEL = {
    "module_name": "pointnet2_cls_ssg",
    "weight_path": "models/best_model_pointnet2_cls_ssg.pth",
    "use_normals": False
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_database():
    print("--- Loading Full Database ---")
    
    db_points = []
    db_labels = []
    db_ids = []
    
    # Track indices for the query category to sample from later
    query_category_indices = []
    global_idx = 0
    
    for cat_name, synset_id in DATABASE_CATEGORIES.items():
        path = CACHE_ROOT / synset_id
        if not path.exists():
            print(f"Skipping {cat_name} (path not found)")
            continue
            
        files = sorted([f for f in os.listdir(path) if f.endswith('.npy')])
        count = len(files)
        print(f"  {cat_name}: Found {count} models")
        
        for f in files:
            file_path = path / f
            pc = np.load(file_path)
            
            db_points.append(pc)
            db_labels.append(cat_name)
            db_ids.append(f)
            
            if cat_name == QUERY_CATEGORY:
                query_category_indices.append(global_idx)
            
            global_idx += 1

    print(f"  Total Database Size: {len(db_points)} models")
    return np.array(db_points), db_labels, db_ids, query_category_indices

def load_pointnet():
    try:
        module_name = POINTNET_MODEL['module_name']
        print(f"Loading PointNet: {module_name}...")
        module = importlib.import_module(module_name)
        model = module.get_model(num_class=40, normal_channel=POINTNET_MODEL['use_normals'])
        
        weight_path = POINTNET_MODEL['weight_path']
        try:
             checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
        except TypeError:
             checkpoint = torch.load(weight_path, map_location=device)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k.replace("module.", "") 
            new_state_dict[name] = v
            
        model.load_state_dict(new_state_dict)
        model.to(device)
        model.eval()
        return model
    except Exception as e:
        print(f"Failed to load PointNet: {e}")
        return None

def compute_metric_for_queries(metric_name, func, query_tensors, db_tensor, batch_size=32):
    """
    Computes distances for multiple queries against the full DB.
    query_tensors: (Num_Queries, P, 3)
    db_tensor: (N, P, 3)
    
    Returns: flattened list of results dictionaries for DataFrame construction
    """
    n_total = db_tensor.shape[0]
    n_queries = query_tensors.shape[0]
    
    # Pre-allocate result matrix (Q, N)
    # We will compute row by row (Query by Query) or Batch by Batch?
    # Batching the DB is better for memory. 
    # For each DB batch, we compare against ALL queries? 
    # Yes, (B_db, P, 3) vs (Q, P, 3).
    # Expanding to (Q, B_db, P, 3) -> 10 * 32 * 8192 * 3 might be heavy.
    # Let's do it query-by-query to be safe on VRAM, as time is handled by the loop.
    
    all_dists = np.zeros((n_queries, n_total), dtype=np.float32)
    
    for q_idx in range(n_queries):
        start_t = time.time()
        curr_query = query_tensors[q_idx : q_idx+1] # (1, P, 3)
        
        # Iterate DB
        for i in tqdm(range(0, n_total, batch_size), desc=f"{metric_name} Q{q_idx+1}/{n_queries}"):
            batch_db = db_tensor[i : min(i+batch_size, n_total)]
            curr_batch_size = batch_db.shape[0]
            
            # Expand Query
            batch_query = curr_query.expand(curr_batch_size, -1, -1)
            
            with torch.no_grad():
                try:
                    dists = func(batch_query, batch_db)
                    all_dists[q_idx, i : i+curr_batch_size] = dists.cpu().numpy()
                except RuntimeError as e:
                     if "out of memory" in str(e):
                          # Fallback logic if needed, though batch sizes should be tuned
                          torch.cuda.empty_cache()
                          for k in range(curr_batch_size):
                              dists_k = func(batch_query[k:k+1], batch_db[k:k+1])
                              all_dists[q_idx, i+k] = dists_k.item()
                     else:
                         raise e
        
        print(f"  > Query {q_idx+1} finished in {time.time()-start_t:.1f}s")
        
    return all_dists

def plot_aggregated_distribution(results_df, metric_name):
    fig, ax = plt.subplots(figsize=FIGSIZE["distribution"])
    
    # We aggregate all query results together. 
    # The plot shows: "If I pick a random chair, what is the distance distribution to... Chairs vs Tables vs Airplanes"
    
    # Use category colors from thesis style
    category_color_map = CATEGORY_COLORS
    
    for cat in DATABASE_CATEGORIES.keys():
        subset = results_df[results_df['Target_Category'] == cat]
        color = category_color_map.get(cat, '#4A7FC1')  # Default to Steel Blue if not found
        sns.kdeplot(subset[metric_name], label=cat, fill=True, alpha=0.35, ax=ax, color=color, linewidth=2.0)
        
    ax.set_title(f"Aggregated Distribution of {metric_name} (10 Random Chair Queries)", fontsize=14)
    ax.set_xlabel("Distance", fontsize=13)
    ax.set_ylabel("Density", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.8)
    
    path = OUTPUT_DIR / f"23_robust_dist_{metric_name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved plot to {path}")
    plt.close(fig)

def main():
    torch.set_grad_enabled(False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(RANDOM_SEED)
    
    # 1. Load Data
    db_points_np, db_labels, db_ids, potential_query_indices = load_database()
    
    # 2. Select Queries
    selected_indices = random.sample(potential_query_indices, NUM_QUERIES)
    print(f"\nSelected {NUM_QUERIES} Query Models (Indices in DB): {selected_indices}")
    
    # Extract Query Point Clouds
    queries_np = db_points_np[selected_indices]
    
    # Move to GPU
    print("Moving data to GPU...")
    db_tensor = torch.tensor(db_points_np, dtype=torch.float32).to(device)
    queries_tensor = torch.tensor(queries_np, dtype=torch.float32).to(device) # (10, 8192, 3)
    
    # Base DataFrame structure: We will have N_Queries * N_DB rows?
    # No, that's 10 * 19,000 = 190,000 rows. CSV will be ~10-20MB. Acceptable.
    
    # Prepare result storage
    # We'll create the DataFrame at the end to avoid fragmentation
    # dict: Metric -> Matrix (Q, N)
    metric_results = {}
    
    # --- Metrics ---
    
    # 1. Chamfer
    print("\n--- Running Chamfer Distance ---")
    t0 = time.time()
    metric_results['Chamfer'] = compute_metric_for_queries("Chamfer", chamfer_distance_torch, queries_tensor, db_tensor, batch_size=32)
    print(f"Total Chamfer Time: {time.time()-t0:.1f}s")
    
    # 2. Hausdorff
    print("\n--- Running Hausdorff Distance ---")
    t0 = time.time()
    metric_results['Hausdorff'] = compute_metric_for_queries("Hausdorff", hausdorff_distance_torch, queries_tensor, db_tensor, batch_size=32)
    print(f"Total Hausdorff Time: {time.time()-t0:.1f}s")

    # 3. APML
    print("\n--- Running APML ---")
    t0 = time.time()
    metric_results['APML'] = compute_metric_for_queries("APML", apml_torch, queries_tensor, db_tensor, batch_size=16)
    print(f"Total APML Time: {time.time()-t0:.1f}s")
    
    # 4. PointNet
    print("\n--- Running PointNet ---")
    t0 = time.time()
    model = load_pointnet()
    if model:
        # 3a. Precompute DB Features
        db_input = db_tensor.permute(0, 2, 1) # (N, 3, P)
        if POINTNET_MODEL['use_normals']:
            zeros = torch.zeros_like(db_input)
            db_input = torch.cat([db_input, zeros], dim=1)
            
        db_features = []
        batch_size = 50
        print("  Extracting DB Features...")
        for i in tqdm(range(0, len(db_input), batch_size)):
            batch = db_input[i : min(i+batch_size, len(db_input))]
            out = model(batch)
            feats = out[1] if isinstance(out, tuple) else out
            db_features.append(feats.cpu()) # Keep on CPU until concatenation
            
        db_features = torch.cat(db_features).to(device) # (N, 1024)
        # Ensure 2D
        db_features = db_features.reshape(db_features.shape[0], -1)
        db_features = F.normalize(db_features, p=2, dim=1)
        
        # 3b. Extract Query Features (Can just pick from DB features)
        # We know the indices: selected_indices
        query_features = db_features[selected_indices] # (Q, 1024)
        
        # 3c. Compute Cosine Distance (Matrix Mult)
        print("  Computing Cosine Similarity Matrix...")
        # (Q, 1024) @ (1024, N) -> (Q, N)
        sim_matrix = torch.mm(query_features, db_features.t())
        dist_matrix = 1.0 - sim_matrix
        metric_results['PointNet_CosineDist'] = dist_matrix.cpu().numpy()
        print(f"Total PointNet Time: {time.time()-t0:.1f}s")
        
    # 4. EMD
    print("\n--- Running EMD (Full) ---")
    print("Warning: This will take significant time (~2-3 hours).")
    t0 = time.time()
    # Batch size 2 for safety with 8192 points
    metric_results['EMD'] = compute_metric_for_queries("EMD", sinkhorn_emd, queries_tensor, db_tensor, batch_size=2)
    print(f"Total EMD Time: {time.time()-t0:.1f}s")
    
    # --- Compilation & Saving ---
    print("\n--- Compiling Results ---")
    
    # We want a DataFrame with one row per pairwise comparison
    # Rows: 190,000
    # Cols: Query_ID, Target_ID, Target_Category, Chamfer, Hausdorff, EMD, PointNet...
    
    # Replicate Target labels Q times
    # labels list is length N. We need length N*Q
    # q indices need to be repeated N times
    
    n_db = len(db_points_np)
    
    # Vectorized construction
    target_cats_col = np.tile(db_labels, NUM_QUERIES) # [Cat1, Cat2... CatN, Cat1, Cat2...]
    target_ids_col = np.tile(db_ids, NUM_QUERIES)
    
    # Query IDs: [0,0,0... 1,1,1...]
    query_idx_col = np.repeat(range(NUM_QUERIES), n_db)
    
    df_dict = {
        'Query_Index': query_idx_col,
        'Target_Category': target_cats_col,
        'Target_ID': target_ids_col
    }
    
    for metric, matrix in metric_results.items():
        # Flatten matrix (Q, N) -> (Q*N,)
        # Check order: flatten() is usually Row-Major (C-style), which matches our construction
        # Row 0 (all DB), Row 1 (all DB)...
        df_dict[metric] = matrix.flatten()
        
    df = pd.DataFrame(df_dict)
    
    csv_path = OUTPUT_DIR / "23_robust_retrieval_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved Full Results to {csv_path}")
    
    # --- Plotting ---
    print("Generating Aggregated Plots...")
    for metric in metric_results.keys():
        plot_aggregated_distribution(df, metric)
        
    print("Experiment 23 Complete.")

if __name__ == "__main__":
    main()
