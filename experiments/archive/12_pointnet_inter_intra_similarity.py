# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 12: PointNet Inter/Intra Category Similarity

Basic Idea:
Use the PointNet++ feature extractor to compute cosine similarities between
objects of the same category (Intra) and different categories (Inter).

Specific Categories:
- Chairs: 03001627
- Buses:  02924116
"""

import sys
import os
import matplotlib
import numpy as np
import pandas as pd
# Fix for "qt.qpa.plugin" error on headless linux
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Apply thesis style
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from thesis_style import apply_thesis_style, CMAPS, FIGSIZE
apply_thesis_style()

from src.config import SHAPENET_ROOT
from src.data_loader import load_mesh
from src.sampling import uniform_sampling
from src.models import PointNetSimilarity

# --- Configuration ---
CATEGORIES = {
    "Chairs": "03001627",
    "Buses": "02924116",
    "Tables": "04379243"
}
NUM_MODELS = 10
NUM_POINTS = 8192
script_dir = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '12'))
# ---------------------

def get_models_from_category(synset_id, num_models):
    """
    Locates and returns a list of paths to model_normalized.obj for a given synset ID.
    Same logic as Experiment 03.
    """
    if SHAPENET_ROOT is None:
        raise FileNotFoundError("ShapeNet folder not found on this machine!")

    # Try paths
    # 1. root/synset/synset/models/model_normalized.obj (Common structure)
    # 2. root/synset/models/model_normalized.obj
    
    # Heuristic: search recursively for .obj files in the synset folder, take first N
    category_path = SHAPENET_ROOT / synset_id 
    if not category_path.exists():
         # Sometimes datasets have double nesting like ShapeNetCore.v2/02924116/02924116
         category_path = SHAPENET_ROOT / synset_id / synset_id
    
    if not category_path.exists():
        print(f"Warning: Category path {category_path} does not exist.")
        return []

    # Find all obj files
    # Note: Using rglob might be slow if there are thousands.
    # We just need to find enough.
    found_paths = []
    
    # We walk the directory to find model folders
    # Assumes structure: category/model_id/models/model_normalized.obj
    count = 0
    for root, dirs, files in os.walk(category_path):
        for file in files:
            if file.endswith('.obj') or file.endswith('.ply'):
                found_paths.append(Path(root) / file)
                count += 1
                if count >= num_models:
                    return found_paths
    
    return found_paths

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Initialize Metric
    print("Initializing PointNet Model...")
    metric = PointNetSimilarity(model_path="models/best_model_pointnet2_cls_ssg.pth")
    
    # 2. Load Data
    data_points = {} # "Category_Index": features
    labels = []
    feature_list = []
    names = []
    
    for cat_name, synset_id in CATEGORIES.items():
        print(f"Loading {cat_name} ({synset_id})...")
        paths = get_models_from_category(synset_id, NUM_MODELS)
        
        if len(paths) < NUM_MODELS:
            print(f"Warning: Only found {len(paths)} models for {cat_name}")
            
        for i, path in enumerate(paths):
            try:
                mesh = load_mesh(path)
                points = uniform_sampling(mesh, n_points=NUM_POINTS)
                features = metric.get_features(points)
                
                key = f"{cat_name}_{i+1}"
                data_points[key] = features
                
                labels.append(cat_name)
                feature_list.append(features)
                names.append(key)
                
            except Exception as e:
                print(f"Error processing {path}: {e}")

    # 3. Compute Similarity Matrix
    n_samples = len(feature_list)
    sim_matrix = np.zeros((n_samples, n_samples))
    
    print("Computing Similarity Matrix...")
    # Normalize features once for efficiency (Cosine Similarity = dot(u, v) if normalized)
    # get_features returns numpy array
    feature_stack = np.stack(feature_list) # (N, 1024)
    
    # L2 Normalize
    norms = np.linalg.norm(feature_stack, axis=1, keepdims=True)
    feature_stack = feature_stack / (norms + 1e-8)
    
    # Compute Gram matrix
    sim_matrix = np.dot(feature_stack, feature_stack.T)
    
    # 4. Save and Plot
    # Dataframe for easy viewing
    df = pd.DataFrame(sim_matrix, index=names, columns=names)
    df.to_csv(OUTPUT_DIR / "12_similarity_matrix.csv")
    
    # Plot Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df, annot=False, cmap='viridis', vmin=0, vmax=1)
    
    # Draw separator lines between categories
    # Assuming we loaded them in order
    ticks = np.arange(n_samples)
    
    # Find indices where category changes
    change_points = []
    current_cat = labels[0]
    for i, cat in enumerate(labels):
        if cat != current_cat:
            change_points.append(i)
            current_cat = cat
            
    for p in change_points:
        plt.axhline(p, color='white', linewidth=2)
        plt.axvline(p, color='white', linewidth=2)
        
    plt.title("PointNet++ Cosine Similarity Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "12_similarity_heatmap.png")
    print(f"Saved heatmap to {OUTPUT_DIR / '12_similarity_heatmap.png'}")
    
    # 5. Calculate Intra/Inter Statistics
    intra_sims = []
    inter_sims = []
    
    for i in range(n_samples):
        for j in range(i + 1, n_samples): # Upper triangle
            sim = sim_matrix[i, j]
            if labels[i] == labels[j]:
                intra_sims.append(sim)
            else:
                inter_sims.append(sim)
                
    print("\n--- Statistics ---")
    print(f"Average Intra-Category Similarity: {np.mean(intra_sims):.4f} +/- {np.std(intra_sims):.4f}")
    print(f"Average Inter-Category Similarity: {np.mean(inter_sims):.4f} +/- {np.std(inter_sims):.4f}")
    
    # Save statistics
    with open(OUTPUT_DIR / "12_statistics.txt", "w") as f:
        f.write(f"Average Intra-Category Similarity: {np.mean(intra_sims):.4f} +/- {np.std(intra_sims):.4f}\n")
        f.write(f"Average Inter-Category Similarity: {np.mean(inter_sims):.4f} +/- {np.std(inter_sims):.4f}\n")

if __name__ == "__main__":
    main()
