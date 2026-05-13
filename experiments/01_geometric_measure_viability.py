# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 01: Geometric Measure Viability

Basic Idea:
Implement and test Chamfer Distance, Earth Movers Distance, and Adaptive Probabilistic Matching Loss.

Questions:
1. Are the implementations robust and correct?
2. Which implementation is easy to use and correct?
3. EMD with PyEMD or with SciPy?
4. Is my basic project structure working?
"""
import sys
import os
import argparse

# Add the project root to sys.path so the script can import from src/.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import SHAPENET_ROOT
from src.data_loader import load_mesh, save_point_cloud
from src.sampling import uniform_sampling, farthest_point_sampling
from src.metrics.geometric import METRIC_REGISTRY

def main():
    if SHAPENET_ROOT is None:
        raise FileNotFoundError("ShapeNet folder not found on this machine! Check src/config.py.")
        
    print(f"Working with data at: {SHAPENET_ROOT}")

    # --- MAIN EXECUTION ---
    # Replace this with a real path to a .obj file in your ShapeNet folder
    # Example path structure: ShapeNetCore.v2/02691156/{hash}/models/model_normalized.obj
    # 04379243/04379243/1a3cf7fca32910c4107b7172b5e0318e/models/model_normalized.obj
    sample_path = SHAPENET_ROOT / "04379243/04379243/1a3cf7fca32910c4107b7172b5e0318e/models/model_normalized.obj"

    if os.path.exists(sample_path):
        # 1. Load
        mesh = load_mesh(sample_path)
        
        # 2. Generate two different point clouds to compare
        pc_uniform = uniform_sampling(mesh, 1024)
        
        # For FPS, we usually start with a dense uniform sample, then downsample
        dense_pc = uniform_sampling(mesh, 4096)
        pc_fps = farthest_point_sampling(dense_pc, 1024)
        
        print(f"Uniform shape: {pc_uniform.shape}")
        print(f"FPS shape:     {pc_fps.shape}")
        
        # 3. Calculate Metrics
        print(f"-"*30)
        print("Calculating Metrics:")
        results = {}
        for name, metric_fn in METRIC_REGISTRY.items():
            try:
                val = metric_fn(pc_uniform, pc_fps)
                results[name] = val
                print(f"{name:<15}: {val:.6f}")
            except Exception as e:
                print(f"{name:<15}: Error ({e})")
        print(f"-"*30)

        # --- 4. SAVE FOR INSPECTION ---
        # Define output directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, '..', 'results', '01')
        os.makedirs(output_dir, exist_ok=True)

        # We grab the model ID from the path to make the filename unique
        # e.g., if path is .../3bee21.../models/..., model_id is "3bee21..."
        model_id = sample_path.parts[-3]
        
        save_point_cloud(pc_uniform, os.path.join(output_dir, f"01_{model_id}_uniform.ply"))
        save_point_cloud(pc_fps,     os.path.join(output_dir, f"01_{model_id}_fps.ply"))
        save_point_cloud(dense_pc,   os.path.join(output_dir, f"01_{model_id}_dense.ply"))
        
        # Save metrics to a file
        with open(os.path.join(output_dir, "01_metrics.txt"), "w") as f:
            for name, val in results.items():
                f.write(f"{name}: {val}\n")
            
        print(f"Results saved to {output_dir}")
    else:
        print("Update 'sample_path' to a valid ShapeNet .obj file!") 

if __name__ == "__main__":
    main()
