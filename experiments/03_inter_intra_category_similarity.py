# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 03: Inter Intra Category Similarity

Basic Idea:
Compare distance between point clouds within a category vs distances to other categories, specifically comparing specific subsets (e.g. Tables vs others).

Questions:
1. Is intra-category distance smaller than inter-category distance?
2. Does the distance difference increase for subjectively more different categories?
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
# Primary Category: The baseline category to compare against
PRIMARY_CATEGORY_ID = "04379243"  # Tables

# Comparison Categories: List of other categories to compare the primary one with
# 02924116 = Bus, 03001627 = Chair
COMPARISON_CATEGORY_IDS = ["02924116", "03001627", "02942699", "03790512", "04225987"] 

# Number of models to load from EACH category (primary and comparisons)
NUM_MODELS = 10 

# Point Cloud resolution
NUM_POINTS = 1024
# ---------------------

def get_models_from_category(synset_id, num_models):
    """
    Locates and returns a list of paths to model_normalized.obj for a given synset ID.
    """
    if SHAPENET_ROOT is None:
        raise FileNotFoundError("ShapeNet folder not found on this machine!")

    # Try standard ShapeNetCore.v2 structure: root/synset/synset/...
    # Or simplified: root/synset/...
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

def main():
    print(f"--- Experiment 03: General Inter vs Intra Category Metrics ---")
    print(f"Primary Category: {PRIMARY_CATEGORY_ID}")
    print(f"Comparison Categories: {COMPARISON_CATEGORY_IDS}")
    print(f"Models per category: {NUM_MODELS}")
    
    # 1. Load Primary Data
    print(f"\nLoading Primary Category ({PRIMARY_CATEGORY_ID})...")
    primary_paths = get_models_from_category(PRIMARY_CATEGORY_ID, NUM_MODELS)
    if len(primary_paths) < NUM_MODELS:
        print(f"Error: Not enough primary models found. Found {len(primary_paths)}, required {NUM_MODELS}.")
        return
        
    primary_pcs = load_and_sample(primary_paths, NUM_POINTS)
    if len(primary_pcs) < NUM_MODELS:
        print(f"Error: Could not sample all primary models.")
        return

    # 2. Load Comparison Data
    comparison_pcs_map = {} # {cat_id: [pc1, pc2...]}
    
    for cat_id in COMPARISON_CATEGORY_IDS:
        print(f"Loading Comparison Category ({cat_id})...")
        paths = get_models_from_category(cat_id, NUM_MODELS)
        if len(paths) < NUM_MODELS:
            print(f"Warning: Not enough models for {cat_id}. Found {len(paths)}, required {NUM_MODELS}. Skipping...")
            continue
            
        pcs = load_and_sample(paths, NUM_POINTS)
        if len(pcs) == NUM_MODELS:
            comparison_pcs_map[cat_id] = pcs
        else:
             print(f"Warning: Failed to sample valid pcs for {cat_id}.")

    if not comparison_pcs_map:
        print("Error: No valid comparison categories found.")
        return

    # Results Storage
    intra_results = {name: [] for name in METRIC_REGISTRY.keys()}
    inter_results = {name: [] for name in METRIC_REGISTRY.keys()}

    print("\nStarting Comparisons...")
    
    # 3. Run Comparisons
    # Iterate over every Primary Model
    for i in range(len(primary_pcs)):
        print(f"Processing Primary Model {i+1}/{len(primary_pcs)}...")
        
        source = primary_pcs[i]
        
        # A. Intra-Category (Primary vs Other Primary)
        for j in range(len(primary_pcs)):
            if i == j: 
                continue # Skip self-comparison
                
            target = primary_pcs[j]
            for name, metric_fn in METRIC_REGISTRY.items():
                try:
                    score = metric_fn(source, target)
                    intra_results[name].append(score)
                except Exception as e:
                    pass

        # B. Inter-Category (Primary vs All Models in All Comparison Categories)
        for cat_id, targets in comparison_pcs_map.items():
            for target in targets:
                for name, metric_fn in METRIC_REGISTRY.items():
                    try:
                        score = metric_fn(source, target)
                        inter_results[name].append(score)
                    except Exception as e:
                        pass

    # 4. Report
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    print(f"{'Metric':<10} | {'Type':<10} | {'Avg Distance':<15} | {'Std Dev':<15} | {'Delta (Inter-Intra)':<20}")
    print("-" * 80)
    
    for name in METRIC_REGISTRY.keys():
        avg_intra = None
        has_intra = False

        # Intra
        vals_intra = intra_results[name]
        if vals_intra:
            avg_intra = np.mean(vals_intra)
            std_intra = np.std(vals_intra)
            print(f"{name:<10} | {'Intra':<10} | {avg_intra:<15.6f} | {std_intra:<15.6f} | {'-':<20}")
            has_intra = True
        else:
            print(f"{name:<10} | {'Intra':<10} | {'N/A':<15} | {'N/A':<15} | {'-':<20}")
            
        # Inter
        vals_inter = inter_results[name]
        if vals_inter:
            avg_inter = np.mean(vals_inter)
            std_inter = np.std(vals_inter)
            
            delta_str = "N/A"
            if has_intra:
                delta = avg_inter - avg_intra
                delta_str = f"{delta:+.6f}"
                
            print(f"{name:<10} | {'Inter':<10} | {avg_inter:<15.6f} | {std_inter:<15.6f} | {delta_str:<20}")
        else:
             print(f"{name:<10} | {'Inter':<10} | {'N/A':<15} | {'N/A':<15} | {'N/A':<20}")
             
        print("-" * 80)
    
    # Save to file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '..', 'results', '03')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, "03_similarity_results.txt")
    with open(output_file, 'w') as f:
        f.write("RESULTS SUMMARY\n")
        f.write("="*80 + "\n")
        f.write(f"{'Metric':<10} | {'Type':<10} | {'Avg Distance':<15} | {'Std Dev':<15} | {'Delta (Inter-Intra)':<20}\n")
        f.write("-" * 80 + "\n")

        for name in METRIC_REGISTRY.keys():
            avg_intra = None
            has_intra = False

            # Intra
            vals_intra = intra_results[name]
            if vals_intra:
                avg_intra = np.mean(vals_intra)
                std_intra = np.std(vals_intra)
                f.write(f"{name:<10} | {'Intra':<10} | {avg_intra:<15.6f} | {std_intra:<15.6f} | {'-':<20}\n")
                has_intra = True
            else:
                f.write(f"{name:<10} | {'Intra':<10} | {'N/A':<15} | {'N/A':<15} | {'-':<20}\n")
                
            # Inter
            vals_inter = inter_results[name]
            if vals_inter:
                avg_inter = np.mean(vals_inter)
                std_inter = np.std(vals_inter)
                
                delta_str = "N/A"
                if has_intra:
                    delta = avg_inter - avg_intra
                    delta_str = f"{delta:+.6f}"
                    
                f.write(f"{name:<10} | {'Inter':<10} | {avg_inter:<15.6f} | {std_inter:<15.6f} | {delta_str:<20}\n")
            else:
                f.write(f"{name:<10} | {'Inter':<10} | {'N/A':<15} | {'N/A':<15} | {'N/A':<20}\n")
                
            f.write("-" * 80 + "\n")
            
    print(f"\nResults saved to {output_file}")

if __name__ == "__main__":
    main()
