# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 22: Retrieval Task (1 vs Database)

Description:
Selects a single Query Model (e.g., a Chair) and compares it against the entire
database of specific categories (Chairs, Tables, Airplanes).

Goal:
Assess how well each metric (Chamfer, Hausdorff, EMD, PointNet) separates
the query's class from dissimilar classes.

Metrics:
1. Chamfer Distance (Geometric)
2. Hausdorff Distance (Geometric)
3. PointNet Cosine Similarity (Deep Learning)
4. EMD (Geometric) - WARNING: VERY SLOW for full database.

Output:
- Histograms showing distance distributions for each category.
- Separation Statistics.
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
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../models')))

from src.metrics.geometric import (
    chamfer_distance_torch, 
    hausdorff_distance_torch, 
    sinkhorn_emd,
    apml_torch
)
import importlib

# --- Configuration ---
# Categories to include in the database
DATABASE_CATEGORIES = {
    "Chairs": "03001627",
    "Tables": "04379243",
    "Airplanes": "02691156"
}

QUERY_CATEGORY = "Chairs"
QUERY_INDEX = 0  # Index of the model to use as query within the query category

# Set to None to process ALL models (Warning: EMD will take forever)
# Set to integer (e.g. 100) for debugging/quick runs
# Per user request: "compare it with all chairs, tables and airplanes" 
# But practically, EMD with 19k models is ~13 hours. 
# We will use a flag for EMD.
SKIP_EMD_FULL = False 

script_dir = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = Path(os.path.join(script_dir, '..', 'data', 'ShapeNet_8192_point_samples'))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '22'))

# PointNet Config
POINTNET_MODEL = {
    "module_name": "pointnet2_cls_ssg",
    "weight_path": "models/best_model_pointnet2_cls_ssg.pth",
    "use_normals": False
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_data():
    print("--- Loading Database ---")
    
    db_points = []
    db_labels = []
    db_paths = []
    
    query_pc = None
    
    for cat_name, synset_id in DATABASE_CATEGORIES.items():
        path = CACHE_ROOT / synset_id
        if not path.exists():
            print(f"Skipping {cat_name} (path not found)")
            continue
            
        files = sorted([f for f in os.listdir(path) if f.endswith('.npy')])
        
        # Cap at 1000 models per category per user request
        files = files[:1000]
        
        print(f"  {cat_name}: Found {len(files)} models")
        
        for idx, f in enumerate(files):
            file_path = path / f
            pc = np.load(file_path)
            
            # Check if this is our query model
            if cat_name == QUERY_CATEGORY and idx == QUERY_INDEX:
                query_pc = pc
                print(f"  [Info] Selected Query Model: {cat_name} #{idx} ({f})")
            
            # Add to database (including the query itself, for sanity check distance=0)
            db_points.append(pc)
            db_labels.append(cat_name)
            db_paths.append(str(file_path))

    return np.array(db_points), db_labels, db_paths, query_pc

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

def compute_geometric_metric(metric_name, func, query_tensor, db_tensor, batch_size=32):
    """
    Computes 1-to-N distances.
    query_tensor: (1, P, 3)
    db_tensor: (N, P, 3)
    """
    n_total = db_tensor.shape[0]
    distances = []
    
    # Expand query to batch size once? No, we iterate DB.
    # We'll batch the DB.
    
    for i in tqdm(range(0, n_total, batch_size), desc=f"{metric_name}"):
        batch_db = db_tensor[i : min(i+batch_size, n_total)]
        curr_batch_size = batch_db.shape[0]
        
        # Expand query to match this batch
        batch_query = query_tensor.expand(curr_batch_size, -1, -1)
        
        with torch.no_grad():
            try:
                dists = func(batch_query, batch_db)
                distances.append(dists.cpu().numpy())
            except RuntimeError as e:
                 if "out of memory" in str(e):
                      print("OOM, switching to size 1")
                      torch.cuda.empty_cache()
                      # Fallback
                      for k in range(curr_batch_size):
                          dists.append(func(batch_query[k:k+1], batch_db[k:k+1]).cpu().numpy())
                 else:
                     raise e
                     
    return np.concatenate(distances)

def plot_distribution(results_df, metric_name):
    plt.figure(figsize=(10, 6))
    
    for cat in DATABASE_CATEGORIES.keys():
        subset = results_df[results_df['Category'] == cat]
        sns.kdeplot(subset[metric_name], label=cat, fill=True, alpha=0.3)
        
    plt.title(f"Distribution of {metric_name} (Query: {QUERY_CATEGORY})")
    plt.xlabel("Distance")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    path = OUTPUT_DIR / f"22_dist_{metric_name}.png"
    plt.savefig(path)
    print(f"Saved plot to {path}")
    plt.close()

def main():
    torch.set_grad_enabled(False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load Data
    db_points_np, db_labels, db_paths, query_pc_np = load_data()
    
    if query_pc_np is None:
        print("Error: Query model not found.")
        return

    # Convert to Tensor
    print("Moving data to GPU...")
    db_tensor = torch.tensor(db_points_np, dtype=torch.float32).to(device)
    query_tensor = torch.tensor(query_pc_np, dtype=torch.float32).unsqueeze(0).to(device)
    
    results = {'Category': db_labels}
    
    # 1. Chamfer
    print("\n--- Running Chamfer Distance ---")
    start = time.time()
    d_chamfer = compute_geometric_metric("Chamfer", chamfer_distance_torch, query_tensor, db_tensor)
    results['Chamfer'] = d_chamfer
    print(f"Chamfer Time: {time.time() - start:.2f}s")
    
    # 2. Hausdorff
    print("\n--- Running Hausdorff Distance ---")
    start = time.time()
    d_haus = compute_geometric_metric("Hausdorff", hausdorff_distance_torch, query_tensor, db_tensor)
    results['Hausdorff'] = d_haus
    print(f"Hausdorff Time: {time.time() - start:.2f}s")

    # 3. APML
    print("\n--- Running APML ---")
    start = time.time()
    # Batch size might need to be smaller for APML if it's memory hungry
    d_apml = compute_geometric_metric("APML", apml_torch, query_tensor, db_tensor, batch_size=16)
    results['APML'] = d_apml
    print(f"APML Time: {time.time() - start:.2f}s")
    
    # 4. PointNet
    print("\n--- Running PointNet ---")
    model = load_pointnet()
    if model:
        # Prepare Inputs: (B, 3, N)
        db_input = db_tensor.permute(0, 2, 1) # (N, 3, P)
        
        if POINTNET_MODEL['use_normals']:
            # Pad with zeros for 6-channel input
            zeros = torch.zeros_like(db_input)
            db_input = torch.cat([db_input, zeros], dim=1) # (N, 6, P)
        
        # Batch inference for features
        all_features = []
        batch_size = 50 # Safe batch for PointNet Inference
        
        start = time.time()
        for i in tqdm(range(0, len(db_input), batch_size), desc="Extracting Features"):
            batch = db_input[i : min(i+batch_size, len(db_input))]
            out = model(batch)
            feats = out[1] if isinstance(out, tuple) else out
            all_features.append(feats.cpu())
            
        features = torch.cat(all_features).to(device) # (N, 1024)
        features = features.reshape(features.shape[0], -1) # Ensure 2D (N, 1024)
        features = F.normalize(features, p=2, dim=1)
        
        # Query Feature (It's already in the DB list, so we can just grab it by index or recompute)
        # We know we inserted it. But let's find the index of the query in the DB to be safe/explicit.
        # Ideally, we can just take the feature of the query from the computed features.
        # But we need to know exactly which index it was. In load_data we didn't save the global index.
        # Let's recompute query feature specifically to be robust.
        
        query_input = query_tensor.permute(0, 2, 1)
        if POINTNET_MODEL['use_normals']:
             q_zeros = torch.zeros_like(query_input)
             query_input = torch.cat([query_input, q_zeros], dim=1)
             
        q_out = model(query_input)
        q_feat = q_out[1] if isinstance(q_out, tuple) else q_out
        q_feat = q_feat.reshape(1, -1) # Ensure (1, 1024)
        q_feat = F.normalize(q_feat, p=2, dim=1)
        
        # Cosine Similarity: Dot product
        # sim (N,)
        sim = torch.mm(features, q_feat.t()).squeeze().cpu().numpy()
        # Convert to Distance: 1 - sim
        results['PointNet_CosineDist'] = 1 - sim
        print(f"PointNet Time: {time.time() - start:.2f}s")

    # 4. EMD
    if not SKIP_EMD_FULL:
        print("\n--- Running EMD (Full) ---")
        # EMD is very slow. Use batch=2.
        d_emd = compute_geometric_metric("EMD", sinkhorn_emd, query_tensor, db_tensor, batch_size=2)
        results['EMD'] = d_emd
    else:
        print("\n--- Skipping EMD (Full) as configured ---")
        
    # Save Results
    df = pd.DataFrame(results)
    csv_path = OUTPUT_DIR / "22_retrieval_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved results to {csv_path}")
    
    # Plotting
    print("Generating Plots...")
    plot_distribution(df, "Chamfer")
    plot_distribution(df, "Hausdorff")
    plot_distribution(df, "APML")
    if 'PointNet_CosineDist' in df.columns:
        plot_distribution(df, "PointNet_CosineDist")
    if 'EMD' in df.columns:
        plot_distribution(df, "EMD")
        
    print("Experiment 22 Complete.")

if __name__ == "__main__":
    main()
