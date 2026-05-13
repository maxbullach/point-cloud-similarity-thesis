# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 15: Dataset Location & Speed Benchmark

Description:
Tests availability and loading speed of the ShapeNet dataset 
from different storage locations (WSL native vs Windows Mount).
Use this to verify your data migration and measure performance gains.
"""

import sys
import os
import time
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_mesh
import src.config

# Define the paths we want to compare
PATHS_TO_TEST = [
    # 1. The new recommended local filesystem path
    "/home/max/cloudcompare/data/ShapeNet",
    
    # 2. Common Windows Mount paths (adjust if yours are different)
    "/mnt/d/Data/ShapeNet",
    "/mnt/c/Data/ShapeNet"
]

# Use a common category for testing (Tables)
TEST_CATEGORY_ID = "04379243" # Tables
NUM_MODELS_TO_TEST = 100

def get_common_models(paths_to_check, category_id, count=100):
    """
    Finds a list of relative paths to models that exist in the first available dataset location.
    Returns: list of Path objects (relative to SHAPENET_ROOT)
    """
    for p_str in paths_to_check:
        path = Path(p_str)
        if not path.exists():
            continue
            
        # Try to find category
        cat_path = path / category_id
        if not cat_path.exists():
            cat_path = path / category_id / category_id
            
        if not cat_path.exists():
            continue
            
        print(f"Fetching Reference Models from: {path}")
        found_models = []
        for root, _, files in os.walk(cat_path):
            for f in files:
                if f.endswith('.obj') or f.endswith('.ply'):
                    full_path = Path(root) / f
                    try:
                        rel_path = full_path.relative_to(path)
                        found_models.append(rel_path)
                        if len(found_models) >= count:
                            return found_models
                    except ValueError:
                        continue
        return found_models
    return []

def test_path_performance(path_str, relative_paths):
    print(f"\n{'-'*60}")
    print(f"Testing location: {path_str}")
    
    base_path = Path(path_str)
    
    if not base_path.exists():
        print(f"❌ Path not found.")
        return

    # Detect filesystem type
    fs_type = "Windows Mount (Slow 🐢)" if "/mnt/" in path_str and not "/home/" in path_str else "Linux Native (Fast 🚀)"
    print(f"ℹ️  Filesystem: {fs_type}")

    if not relative_paths:
        print("⚠️  No model paths provided to test.")
        return

    print(f"🔄 Loading {len(relative_paths)} models...")
    
    t_start = time.time()
    loaded_count = 0
    
    # Using simple loop instead of tqdm to minimize dependencies if needed
    for rel_path in relative_paths:
        full_path = base_path / rel_path
        try:
            # We trust load_mesh handles the loading
            mesh = load_mesh(full_path)
            # Access vertices to force read
            _ = len(mesh.vertices)
            loaded_count += 1
        except Exception:
            pass
            
    t_total = time.time() - t_start
    
    if loaded_count == 0:
        print("❌ Failed to load any models.")
        return
        
    avg_time = (t_total / loaded_count) * 1000
    print(f"✅ Loaded {loaded_count}/{len(relative_paths)} models")
    print(f"   Total Time: {t_total:.2f} s")
    print(f"   Avg Time:   {avg_time:.2f} ms/model")
    
    return t_total

def main():
    print("========================================")
    print("    DATASET LOADING SPEED TEST")
    print("========================================")
    
    # 1. Find common models to ensure fair comparison
    print("Step 1: Finding test models...")
    test_models = get_common_models(PATHS_TO_TEST, TEST_CATEGORY_ID, NUM_MODELS_TO_TEST)
    
    if not test_models:
        print(f"❌ Could not find {NUM_MODELS_TO_TEST} models in category {TEST_CATEGORY_ID} in any of the paths.")
        print("Please check if your dataset is mounted or copied correctly.")
        return
        
    print(f"✅ Found {len(test_models)} models to use for benchmarking.")
    
    # 2. Run Tests
    results = {}
    for p in PATHS_TO_TEST:
        time_taken = test_path_performance(p, test_models)
        if time_taken:
            results[p] = time_taken

    # 3. Summary
    print(f"\n{'-'*60}")
    print("SUMMARY")
    
    sorted_results = sorted(results.items(), key=lambda x: x[1])
    
    if sorted_results:
        best_path, best_time = sorted_results[0]
        print(f"🏆 Fastest Location: {best_path}")
        print(f"   Time: {best_time:.2f} s")
        
        if len(sorted_results) > 1:
            worst_path, worst_time = sorted_results[-1]
            speedup = worst_time / best_time
            print(f"🚀 Speedup factor: {speedup:.1f}x faster than {worst_path}")
    
    print(f"{'-'*60}")
    
    # Save results
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '..', 'results', '15')
    os.makedirs(output_dir, exist_ok=True)
    
    summary_file = os.path.join(output_dir, "15_benchmark.txt")
    with open(summary_file, "w") as f:
        f.write("Dataset Loading Speed Test Summary\n")
        f.write("==================================\n")
        for p, t in results.items():
            f.write(f"Path: {p}\n   Time: {t:.2f} s\n\n")
            
        if sorted_results:
            best_path, best_time = sorted_results[0]
            f.write(f"Fastest Location: {best_path}\n")
            
            if len(sorted_results) > 1:
                worst_path, worst_time = sorted_results[-1]
                speedup = worst_time / best_time
                f.write(f"Speedup factor: {speedup:.1f}x faster than {worst_path}\n")
    
    print(f"Results saved to {summary_file}")

if __name__ == "__main__":
    main()