# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 21: PointNet Variants Comparison

Description:
This experiment compares different PointNet-based architectures (PointNet++ SSG vs MSG)
for point cloud similarity measurement. It follows the structure of Experiment 20 but
focuses exclusively on Neural Network based metrics.

Models Compared:
1. PointNet++ SSG (Single Scale Grouping)
2. PointNet++ MSG (Multi Scale Grouping)

Methodology:
- Loads pre-trained weights for both models.
- Extracts global feature vectors (1024-dim) for all point clouds in the test set.
- Computes Cosine Similarity matrices for each model.
- Generates heatmaps to visualize class separation capabilities.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import importlib
import matplotlib
# Fix for "qt.qpa.plugin" error on headless linux
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import OrderedDict

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# Add models directory to path so internal imports in models/*.py work (e.g. import pointnet2_utils)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../models')))

# Apply thesis style
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from thesis_style import apply_thesis_style, CMAPS, FIGSIZE
apply_thesis_style()

# --- Configuration ---
CATEGORIES = {
    "Chairs": "03001627",
    "Buses": "02924116",
    "Tables": "04379243",
    "Motorcycles": "03790512"
}

NUM_MODELS = 25  # Total = 100 models
script_dir = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = Path(os.path.join(script_dir, '..', 'data', 'ShapeNet_8192_point_samples'))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '21'))

MODELS_CONFIG = [
    {
        "id": "pointnet2_ssg",
        "name": "PointNet++ SSG",
        "module_name": "pointnet2_cls_ssg",
        "weight_path": "models/best_model_pointnet2_cls_ssg.pth",
        "use_normals": False
    },
    {
        "id": "pointnet2_msg",
        "name": "PointNet++ MSG",
        "module_name": "pointnet2_cls_msg",
        "weight_path": "models/best_model_pointnet2_cls_msg.pth",
        "use_normals": True
    }
]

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
                cbar_kws={"label": "Cosine Similarity"})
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
    print(f"  Saved heatmap to {filename}")

def calculate_and_print_stats(df):
    print("\n  --- Similarity Statistics ---")
    
    # Extract categories from index (Format: Category_ID)
    categories = [idx.split('_')[0] for idx in df.index]
    unique_cats = sorted(list(set(categories)))
    
    intra_similarities = {}
    inter_similarities = []
    
    # Pre-calculate masks for speed/clarity
    cat_array = np.array(categories)
    
    for cat in unique_cats:
        # Mask for this category
        mask = (cat_array == cat)
        
        # Intra: Submatrix of this category
        rows = np.where(mask)[0]
        
        # Get submatrix values
        submatrix  = df.values[np.ix_(rows, rows)]
        
        # Get upper triangle excluding diagonal
        vals = submatrix[np.triu_indices_from(submatrix, k=1)]
        
        if len(vals) > 0:
            avg = np.mean(vals)
            intra_similarities[cat] = avg
            print(f"    Intra-{cat:<12}: {avg:.4f}")
        else:
             print(f"    Intra-{cat:<12}: N/A")

    # Inter: Average of all off-diagonal blocks
    print("    ---")
    for i in range(len(unique_cats)):
        for j in range(i + 1, len(unique_cats)):
            cat_a = unique_cats[i]
            cat_b = unique_cats[j]
            
            mask_a = (cat_array == cat_a)
            mask_b = (cat_array == cat_b)
            
            rows_a = np.where(mask_a)[0]
            cols_b = np.where(mask_b)[0]
            
            submatrix = df.values[np.ix_(rows_a, cols_b)]
            avg = np.mean(submatrix)
            
            print(f"    Inter-{cat_a}-{cat_b}: {avg:.4f}")
            inter_similarities.append(avg)

    # Global Averages
    if intra_similarities:
        avg_intra = np.mean(list(intra_similarities.values()))
        print(f"    OVERALL AVERAGE INTRA: {avg_intra:.4f}")
        
    if inter_similarities:
        avg_inter = np.mean(inter_similarities)
        print(f"    OVERALL AVERAGE INTER: {avg_inter:.4f}")

def load_model_dynamically(module_name, weight_path, use_normals=False):
    print(f"  Loading model: {module_name} (normals={use_normals}) ...")
    try:
        # Import module dynamically
        module = importlib.import_module(module_name)
        
        # Instantiate model (num_class=40 matches training config usually)
        model = module.get_model(num_class=40, normal_channel=use_normals)
        
        # Load weights
        if not os.path.exists(weight_path):
            print(f"    [Error] Weight file not found: {weight_path}")
            return None
            
        # Fix for PyTorch 2.6+ weights_only issue
        try:
            checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
        except TypeError:
             checkpoint = torch.load(weight_path, map_location=device)
             
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint

        # Handle "module." prefix from DataParallel
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k.replace("module.", "") 
            new_state_dict[name] = v
            
        model.load_state_dict(new_state_dict)
        model.to(device)
        model.eval()
        return model
        
    except Exception as e:
        print(f"    [Error] Failed to load model {module_name}: {e}")
        return None

def main():
    if not torch.cuda.is_available():
        print("WARNING: CUDA not found. Running on CPU will be slow.")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start_all = time.time()

    # 1. Load Data
    print("--- Loading Data ---")
    data_list = []
    names = []
    
    for cat_name, synset_id in CATEGORIES.items():
        files = get_cached_models(synset_id, NUM_MODELS)
        print(f"  {cat_name}: {len(files)} models")
        for idx, f in enumerate(files):
            pc = np.load(f)
            data_list.append(pc)
            names.append(f"{cat_name}_{idx+1:02d}")
            
    if not data_list:
        print("No data loaded. Check cache path.")
        return

    # Convert to Tensor (N, 8192, 3) -> (N, 3, 8192) for PointNet
    n_samples = len(data_list)
    all_clouds = torch.tensor(np.array(data_list), device=device)
    # PointNet expects (B, 3, N)
    pn_input = all_clouds.permute(0, 2, 1) 
    
    print(f"Loaded {n_samples} models. Input Shape: {pn_input.shape}")
    
    # 2. Iterate Models
    for config in MODELS_CONFIG:
        print(f"\n--- Processing {config['name']} ---")
        
        use_normals = config.get('use_normals', False)
        model = load_model_dynamically(config['module_name'], config['weight_path'], use_normals=use_normals)
        if model is None:
            continue
            
        t0 = time.time()
        with torch.no_grad():
            # Prepare Input
            if use_normals:
                # Pad with zeros: (B, 3, N) -> (B, 6, N)
                # Concatenate 3 channels of zeros along dim 1
                zeros = torch.zeros_like(pn_input)
                model_input = torch.cat([pn_input, zeros], dim=1)
                print("    [Info] Input padded with zeros for 6-channel model.")
            else:
                model_input = pn_input

            # Batch Inference
            # Attempt full batch, if OOM, one might need mini-batches (omitted here as 100 models fits easily)
            outputs = model(model_input)
            
            # Extract Features
            features = None
            if isinstance(outputs, tuple):
                # PointNet++ returns (pred, global_feat)
                # global_feat should be (B, 1024)
                if len(outputs) >= 2:
                     # Check which one is the feature vector
                     cand1 = outputs[0]
                     cand2 = outputs[1]
                     
                     # Usually outputs[1] is the feature in PointNet++ utils
                     # Let's verify shape
                     if cand2.shape[1] == 1024:
                         features = cand2
                     elif cand1.shape[1] == 1024:
                          features = cand1
                     else:
                         print("    [Warn] Could not identify 1024-dim feature vector.")
                         features = cand1 # Fallback
            else:
                features = outputs # Maybe just features returned?

            if features is None:
                print("    [Error] No output from model.")
                continue

            features = features.reshape(features.shape[0], -1)
            print(f"  Feature Shape: {features.shape}")

            # Normalize for Cosine Similarity
            features = F.normalize(features, p=2, dim=1)
            
            # Compute Matrix
            sim_matrix = torch.mm(features, features.t())
            
        dt = time.time() - t0
        print(f"  > Inference & Matrix computed in {dt:.3f}s")
        
        # Save Results
        matrix_np = sim_matrix.cpu().numpy()
        df = pd.DataFrame(matrix_np, index=names, columns=names)
        
        csv_path = OUTPUT_DIR / f"21_matrix_{config['id']}.csv"
        df.to_csv(csv_path)
        print(f"  Saved matrix to {csv_path}")
        
        plot_heatmap(df, f"Cosine Similarity ({config['name']})", OUTPUT_DIR / f"21_heatmap_{config['id']}.png")
        
        calculate_and_print_stats(df)

    total_time = time.time() - t_start_all
    print(f"\nTotal Experiment 21 Time: {total_time:.2f}s")

if __name__ == "__main__":
    main()
