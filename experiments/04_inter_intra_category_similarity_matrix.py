# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 04: Inter Intra Category Similarity Matrix

Basic Idea:
Compare distance between point clouds within a category vs distances to other categories across multiple categories, aggregating results into a matrix.

Questions:
1. Is intra-category distance smaller than inter-category distance across multiple categories?
2. Are there categories for which the intra vs inter distance difference is more pronounced/ reversed?
3. Which categories are more similar to each other?
"""
import sys
import os
import time
import numpy as np
from pathlib import Path

# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import SHAPENET_ROOT
from src.data_loader import load_mesh
from src.sampling import uniform_sampling
from src.metrics.geometric import METRIC_REGISTRY

# --- Configuration ---
# List of Category IDs to compare
# 04379243 = Table
# 03001627 = Chair
# 02924116 = Bus
CATEGORY_IDS = ["04379243", "02924116", "03001627", "02942699", "03790512", "04225987"]

# Number of models per category
NUM_MODELS = 5  # Keeping it small for matrix calculation speed

# Point Cloud resolution
NUM_POINTS = 1024
# ---------------------

def get_models_from_category(synset_id, num_models):
    """
    Locates and returns a list of paths to model_normalized.obj for a given synset ID.
    """
    if SHAPENET_ROOT is None:
        raise FileNotFoundError("ShapeNet folder not found on this machine!")

    # Standard ShapeNetCore.v2 path structure
    category_path = SHAPENET_ROOT / synset_id / synset_id
    if not category_path.exists():
        category_path = SHAPENET_ROOT / synset_id
    
    if not category_path.exists():
        print(f"Warning: Category {synset_id} not found at {category_path}")
        return []

    all_entries = sorted([d for d in category_path.iterdir() if d.is_dir()])
    valid_models = []
    
    for entry in all_entries:
        obj_path = entry / "models" / "model_normalized.obj"
        if obj_path.exists():
            valid_models.append(obj_path)
            if len(valid_models) >= num_models:
                break
    
    return valid_models

def load_and_sample(paths, num_points):
    """Loads meshes from paths and samples point clouds."""
    pcs = []
    for p in paths:
        try:
            mesh = load_mesh(p)
            pcs.append(uniform_sampling(mesh, num_points))
        except Exception as e:
            print(f"Error loading/sampling {p}: {e}")
    return pcs

def calculate_average_metric(source_pcs, target_pcs, metric_fn, is_intra=False):
    """
    Calculates the average metric score between two sets of point clouds.
    If is_intra is True, avoids self-comparison diagonal.
    """
    scores = []
    for i, source in enumerate(source_pcs):
        for j, target in enumerate(target_pcs):
            if is_intra and i == j:
                continue # Skip self-comparison for intra-category
            
            try:
                val = metric_fn(source, target)
                scores.append(val)
            except:
                pass
    
    if not scores:
        return float('nan')
    return np.mean(scores)

def main():
    print(f"--- Experiment 04: Multi-Category Similarity Matrix ---")
    print(f"Categories: {CATEGORY_IDS}")
    print(f"Models per category: {NUM_MODELS}")
    
    # 1. Load Data for all categories
    dataset = {} # {cat_id: [pc1, pc2...]}
    
    print("\nLoading and Sampling Data...")
    for cat_id in CATEGORY_IDS:
        print(f"Processing Category {cat_id}...")
        paths = get_models_from_category(cat_id, NUM_MODELS)
        if len(paths) < NUM_MODELS:
            print(f"  Warning: Only found {len(paths)} models (requested {NUM_MODELS}).")
        
        pcs = load_and_sample(paths, NUM_POINTS)
        if pcs:
            dataset[cat_id] = pcs
        else:
            print(f"  Error: No valid models loaded for {cat_id}")

    valid_cats = list(dataset.keys())
    if len(valid_cats) < 1:
        print("Not enough data to proceed.")
        return

    # 2. Compute Matrix
    # Structure: results[metric][row_cat][col_cat] = avg_score
    results = {metric: {} for metric in METRIC_REGISTRY.keys()}
    
    print("\nComputing Metrics Matrix...")
    total_ops = len(METRIC_REGISTRY) * len(valid_cats) * len(valid_cats)
    current_op = 0
    
    for metric_name, metric_fn in METRIC_REGISTRY.items():
        print(f"  Computing {metric_name}...")
        for row_cat in valid_cats:
            results[metric_name][row_cat] = {}
            for col_cat in valid_cats:
                
                is_intra = (row_cat == col_cat)
                source_pcs = dataset[row_cat]
                target_pcs = dataset[col_cat]
                
                avg_val = calculate_average_metric(source_pcs, target_pcs, metric_fn, is_intra)
                results[metric_name][row_cat][col_cat] = avg_val
                
                # Simple progress bar
                current_op += 1
                if current_op % 5 == 0:
                    print(f"    Progress: {current_op}/{total_ops} steps completed")

    # 3. Output Results
    print("\n" + "="*80)
    print("RESULTS SUMMARY (Matrix Format)")
    print("="*80)
    print("Rows = Source Category, Columns = Target Category")
    print("Diagonal = Intra-category, Off-diagonal = Inter-category")
    
    for metric_name in METRIC_REGISTRY.keys():
        print(f"\nMetric: {metric_name.upper()}")
        print("-" * 80)
        
        # Header Row
        header = f"{'Category':<15} |" + "".join([f" {cat:<12} |" for cat in valid_cats])
        print(header)
        print("-" * len(header))
        
        # Data Rows
        for row_cat in valid_cats:
            row_str = f"{row_cat:<15} |"
            for col_cat in valid_cats:
                val = results[metric_name][row_cat][col_cat]
                row_str += f" {val:<12.4f} |"
            print(row_str)
        print("-" * len(header))

    # 4. Aggregated Summary
    print("\n" + "="*80)
    print("AGGREGATED SUMMARY")
    print("="*80)
    print(f"{'Metric':<10} | {'Avg Intra':<15} | {'Avg Inter':<15} | {'Delta':<15} | {'Rel Delta (%)':<15}")
    print("-" * 80)
    
    for metric_name in METRIC_REGISTRY.keys():
        intra_vals = []
        inter_vals = []
        
        for row_cat in valid_cats:
            for col_cat in valid_cats:
                val = results[metric_name][row_cat][col_cat]
                if np.isnan(val): continue
                
                if row_cat == col_cat:
                    intra_vals.append(val)
                else:
                    inter_vals.append(val)
        
        if intra_vals and inter_vals:
            avg_intra = np.mean(intra_vals)
            avg_inter = np.mean(inter_vals)
            delta = avg_inter - avg_intra
            rel_delta = (delta / avg_intra) * 100
            
            print(f"{metric_name:<10} | {avg_intra:<15.4f} | {avg_inter:<15.4f} | {delta:<15.4f} | {rel_delta:<15.2f}")
        else:
             print(f"{metric_name:<10} | {'N/A':<15} | {'N/A':<15} | {'N/A':<15} | {'N/A':<15}")
    print("-" * 80)

    # Save to file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '..', 'results', '04')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, "04_similarity_matrix.txt")
    with open(output_file, 'w') as f:
        f.write("RESULTS SUMMARY (Matrix Format)\n")
        f.write("Rows = Source Category, Columns = Target Category\n")
        f.write("Diagonal = Intra-category, Off-diagonal = Inter-category\n\n")

        for metric_name in METRIC_REGISTRY.keys():
            f.write(f"\nMetric: {metric_name.upper()}\n")
            f.write("-" * 80 + "\n")
            
            # Header Row
            header = f"{'Category':<15} |" + "".join([f" {cat:<12} |" for cat in valid_cats])
            f.write(header + "\n")
            f.write("-" * len(header) + "\n")
            
            # Data Rows
            for row_cat in valid_cats:
                row_str = f"{row_cat:<15} |"
                for col_cat in valid_cats:
                    val = results[metric_name][row_cat][col_cat]
                    row_str += f" {val:<12.4f} |"
                f.write(row_str + "\n")
            f.write("-" * len(header) + "\n")

        # Aggregated
        f.write("\n" + "="*80 + "\n")
        f.write("AGGREGATED SUMMARY\n")
        f.write("="*80 + "\n")
        f.write(f"{'Metric':<10} | {'Avg Intra':<15} | {'Avg Inter':<15} | {'Delta':<15} | {'Rel Delta (%)':<15}\n")
        f.write("-" * 80 + "\n")
        
        for metric_name in METRIC_REGISTRY.keys():
            intra_vals = []
            inter_vals = []
            
            for row_cat in valid_cats:
                for col_cat in valid_cats:
                    val = results[metric_name][row_cat][col_cat]
                    if np.isnan(val): continue
                    
                    if row_cat == col_cat:
                        intra_vals.append(val)
                    else:
                        inter_vals.append(val)
            
            if intra_vals and inter_vals:
                avg_intra = np.mean(intra_vals)
                avg_inter = np.mean(inter_vals)
                delta = avg_inter - avg_intra
                rel_delta = (delta / avg_intra) * 100
                
                f.write(f"{metric_name:<10} | {avg_intra:<15.4f} | {avg_inter:<15.4f} | {delta:<15.4f} | {rel_delta:<15.2f}\n")
            else:
                 f.write(f"{metric_name:<10} | {'N/A':<15} | {'N/A':<15} | {'N/A':<15} | {'N/A':<15}\n")
        f.write("-" * 80 + "\n")
        
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    main()
