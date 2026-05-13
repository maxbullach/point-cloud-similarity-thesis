# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 02: Benchmark Metrics Speed

Basic Idea:
Test the calculation speed of different metrics to estimate time required for processing multiple models.

Questions:
1. How fast can these metrics be calculated? How many seconds per model with 1024 points?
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
from src.sampling import uniform_sampling, farthest_point_sampling
from src.metrics.geometric import METRIC_REGISTRY

def main():
    if SHAPENET_ROOT is None:
        raise FileNotFoundError("ShapeNet folder not found on this machine! Check src/config.py.")

    # Target category: Tables
    # Based on 01_geometric_viability.py structure
    category_path = SHAPENET_ROOT / "04379243" / "04379243"
    
    if not category_path.exists():
        print(f"Error: Category path does not exist: {category_path}")
        # Fallback to try single directory level if user folder structure differs 
        # (Standard ShapeNetCore.v2 is root/04379243/...)
        fallback_path = SHAPENET_ROOT / "04379243"
        if fallback_path.exists() and (fallback_path / "04379243").exists() is False:
             print(f"Found standard path instead: {fallback_path}")
             category_path = fallback_path
        else:
            return

    # Get list of model directories
    print(f"Scanning for models in {category_path}...")
    all_entries = sorted([d for d in category_path.iterdir() if d.is_dir()])
    
    # Filter for those having models/model_normalized.obj
    valid_models = []
    for entry in all_entries:
        if (entry / "models" / "model_normalized.obj").exists():
            valid_models.append(entry)
            
    if not valid_models:
        print("No valid models found with 'models/model_normalized.obj'.")
        return

    # Take first 1000
    num_models = min(1000, len(valid_models))
    selected_models = valid_models[:num_models]
    print(f"Found {len(valid_models)} models. Using first {num_models} for benchmarking.")

    # Storage for timings
    timings = {name: [] for name in METRIC_REGISTRY.keys()}
    timings["sampling"] = []
    
    print("-" * 60)
    print(f"{'Model ID':<40} | {'Metric':<10} | {'Time (s)':<10}")
    print("-" * 60)

    for i, model_dir in enumerate(selected_models):
        model_id = model_dir.name
        obj_path = model_dir / "models" / "model_normalized.obj"
        
        try:
            # Prepare data
            mesh = load_mesh(obj_path)
            
            # --- Measure Sampling Time ---
            t0_sample = time.perf_counter()
            
            # Generate samples (Uniform vs FPS comparison as in experiment 01)
            # Create dense then FPS
            dense_pc = uniform_sampling(mesh, 4096)
            pc_fps = farthest_point_sampling(dense_pc, 1024)
            
            # Create Uniform
            pc_uniform = uniform_sampling(mesh, 1024)
            
            t1_sample = time.perf_counter()
            timings["sampling"].append(t1_sample - t0_sample)
            
            # Run metrics
            for name, metric_fn in METRIC_REGISTRY.items():
                start_time = time.perf_counter()
                try:
                    _ = metric_fn(pc_uniform, pc_fps)
                except Exception as e:
                    print(f"Error calculating {name} for {model_id}: {e}")
                    continue
                end_time = time.perf_counter()

                
                duration = end_time - start_time
                timings[name].append(duration)
                
                # Optional: print per-model progress (can be spammy for 1000 models, maybe print every 100)
                if (i + 1) % 100 == 0 and i > 0:
                     print(f"[{i+1}/{num_models}] {model_id:<30} | {name:<10} | {duration:.4f}")

        except Exception as e:
            print(f"Failed to process {model_id}: {e}")

    print("-" * 60)
    print("Benchmark Results Summary:")
    print(f"{'Metric':<15} | {'Count':<10} | {'Total Time (s)':<15} | {'Avg Time (s)':<15}")
    print("-" * 60)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '..', 'results', '02')
    os.makedirs(output_dir, exist_ok=True)
    
    summary_file_path = os.path.join(output_dir, "02_benchmark_summary.txt")

    with open(summary_file_path, "w") as f:
        f.write(f"{'Metric':<15} | {'Count':<10} | {'Total Time (s)':<15} | {'Avg Time (s)':<15}\n")
        f.write("-" * 60 + "\n")

        for name, times in timings.items():
            if times:
                total_t = sum(times)
                avg_t = total_t / len(times)
                line = f"{name:<15} | {len(times):<10} | {total_t:.4f}          | {avg_t:.4f}"
                print(line)
                f.write(line + "\n")
            else:
                line = f"{name:<15} | 0          | N/A              | N/A"
                print(line)
                f.write(line + "\n")
    print("-" * 60)
    print(f"Results saved to {summary_file_path}")

if __name__ == "__main__":
    main()
