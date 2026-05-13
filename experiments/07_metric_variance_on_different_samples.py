# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 07: Metric Variance On Different Samples

Basic Idea:
Analyze the variance of metrics when calculated on different point samples of the same object on one fixed amount of points.

Questions:
1. How much does the sample selection influence the metric?
"""
import sys
import os
import time
import numpy as np
import pandas as pd
import trimesh
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import SHAPENET_ROOT
from src.sampling import uniform_sampling
from src.metrics.geometric import METRIC_REGISTRY

# --- Configuration ---
NUM_POINTS = 8192
NUM_TRIALS = 25
script_dir = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(script_dir, '..', 'results', '07')
MODELS_OUT_DIR = os.path.join(RESULTS_DIR, '07_models')

def get_test_meshes():
    """
    Returns a list of (name, mesh) tuples.
    Includes synthetic shapes and ShapeNet shapes if available.
    """
    meshes = []
    
    # 1. Synthetic Data
    print("Generating synthetic meshes...")
    # Icosphere (Sphere-like)
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    meshes.append(("Synthetic_Sphere", sphere))
    
    # Cube
    cube = trimesh.creation.box(extents=(1.5, 1.5, 1.5))
    meshes.append(("Synthetic_Cube", cube))
    
    # Torus
    torus = trimesh.creation.torus(major_radius=1.0, minor_radius=0.25)
    meshes.append(("Synthetic_Torus", torus))
    
    # 2. Real Data (ShapeNet)
    if SHAPENET_ROOT and os.path.exists(SHAPENET_ROOT):
        print(f"Searching for meshes in {SHAPENET_ROOT}...")
        found_count = 0
        target_count = 3
        # Walk and find a few OBJs or OFFs
        for root, dirs, files in os.walk(SHAPENET_ROOT):
            for file in files:
                if file.endswith('.obj') or file.endswith('.off'):
                    full_path = os.path.join(root, file)
                    try:
                        # Try loading
                        m = trimesh.load(full_path, force='mesh')
                        
                        # Basic validity check
                        if isinstance(m, trimesh.Trimesh) and len(m.vertices) > 100:
                            # Construct a name from path ID
                            # Structure is usually ShapeNet/02691156/1a04e.../models/model_normalized.obj
                            parts = full_path.split(os.sep)
                            # Attempt to get category and model id if deep enough
                            if len(parts) >= 4:
                                category_id = parts[-4] if parts[-4].isdigit() else "cat"
                                model_id = parts[-3]
                                name = f"ShapeNet_{category_id}_{model_id}"
                            else:
                                name = f"ShapeNet_{os.path.splitext(file)[0]}"
                            
                            meshes.append((name, m))
                            found_count += 1
                    except Exception as e:
                        # print(f"Failed to load {full_path}: {e}")
                        continue
                    
                    if found_count >= target_count:
                        break
            if found_count >= target_count:
                break
    else:
        print("ShapeNet root not found or not configured, skipping real data.")
        
    return meshes

def save_mesh(name, mesh):
    """Saves the mesh to the results directory."""
    if not os.path.exists(MODELS_OUT_DIR):
        os.makedirs(MODELS_OUT_DIR)
    
    filename = os.path.join(MODELS_OUT_DIR, f"{name}.obj")
    print(f"Saving {name} to {filename}")
    mesh.export(filename)

def run_experiment():
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)

    meshes = get_test_meshes()
    
    results = []
    
    print(f"Starting Experiment 07 with {len(meshes)} models.")
    print(f"Settings: N={NUM_POINTS}, Trials={NUM_TRIALS}")
    print(f"Metrics: {list(METRIC_REGISTRY.keys())}")
    
    for name, mesh in meshes:
        print(f"\nProcessing {name}...")
        
        # Save model for reference
        save_mesh(name, mesh)
        
        for i in tqdm(range(NUM_TRIALS), desc=f"Trials for {name}"):
            # Sample two independent sets A and B from the same surface
            # Because we re-call uniform_sampling, we get different random points each time
            points_a = uniform_sampling(mesh, NUM_POINTS)
            points_b = uniform_sampling(mesh, NUM_POINTS)
            
            result_entry = {
                "Model": name,
                "Trial": i,
                "Num_Points": NUM_POINTS,
            }
            
            for metric_name, metric_fn in METRIC_REGISTRY.items():
                try:
                    start_time = time.time()
                    val = metric_fn(points_a, points_b)
                    elapsed_time = time.time() - start_time
                    result_entry[f"{metric_name}_val"] = val
                    result_entry[f"{metric_name}_time"] = elapsed_time
                except Exception as e:
                    # e.g. APML missing
                    # print(f"Skipping {metric_name}: {e}")
                    result_entry[f"{metric_name}_val"] = np.nan
                    result_entry[f"{metric_name}_time"] = np.nan

            results.append(result_entry)
            
    # Save Results
    df = pd.DataFrame(results)
    out_csv = os.path.join(RESULTS_DIR, "07_metric_variance_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")
    
    # Analysis
    print("\n--- Analysis: Variance of Metrics on Same Object ---")
    
    # Dynamically select value columns
    val_cols = [c for c in df.columns if c.endswith("_val")]
    
    if val_cols:
        grouped = df.groupby("Model")[val_cols]
        means = grouped.mean()
        stds = grouped.std()
        cvs = (stds / means) * 100 
        
        print("\nMean Values:")
        print(means)
        print("\nStandard Deviations:")
        print(stds)
        print("\nCoefficient of Variation (%): (Std/Mean * 100)")
        print(cvs)
    else:
        print("No metrics computed successfully.")

if __name__ == "__main__":
    run_experiment()
