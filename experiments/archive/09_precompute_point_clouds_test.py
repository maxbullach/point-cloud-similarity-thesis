# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 09: Precompute Point Clouds (Benchmark)

Description:
Benchmarks the time required to precompute point clouds (8192 points) 
from the raw ShapeNet dataset (OBJ meshes) for a single category (04401088).
Estimates total time for the full 51k dataset.

Output:
Saves precomputed point clouds to data/ShapeNet_8192_point_samples/
"""

import sys
import os
import time
import numpy as np
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import SHAPENET_ROOT
from src.data_loader import load_mesh
from src.sampling import uniform_sampling

# --- Configuration ---
TEST_CATEGORY = "04401088" # Telephones (typically ~1000 models, good sample size)
TARGET_POINTS = 8192
script_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(script_dir, '..', 'results', '09')
OUTPUT_ROOT = Path(os.path.join(output_dir, "ShapeNet_8192_point_samples_test"))
MAX_WORKERS = os.cpu_count() # Use all available cores
# ---------------------

def process_single_model(model_path, output_path):
    """
    Worker function to load, sample, and save one model.
    Must be top-level for multiprocessing pickling.
    """
    try:
        if output_path.exists():
            return "skipped"

        # 1. Load
        mesh = load_mesh(model_path)
        
        # 2. Sample
        points = uniform_sampling(mesh, n_points=TARGET_POINTS)
        
        # 3. Save (using numpy for speed & size)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # DECISION: Using .npy (NumPy binary) instead of .ply
        # - Faster to load (memory mapping support)
        # - Smaller file size (no metadata overhead)
        # - Natively supported by PyTorch/TensorFlow data loaders
        np.save(output_path, points.astype(np.float32))
        
        return "success"
    except Exception as e:
        return f"error: {e}"

def get_models(category_id):
    """Finds all obj files for the given category, unzipping if necessary."""
    if SHAPENET_ROOT is None:
        raise FileNotFoundError("ShapeNet root not correctly configured.")
        
    category_path = SHAPENET_ROOT / category_id
    zip_path = SHAPENET_ROOT / f"{category_id}.zip"

    # 0. Unzip if needed
    if not category_path.exists():
        if zip_path.exists():
            print(f"📂 Unzipping {zip_path}...")
            import zipfile
            t_unzip_start = time.time()
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(SHAPENET_ROOT)
            print(f"✅ Unzipped in {time.time() - t_unzip_start:.2f}s")
        else:
            # Maybe it is inside a nested folder (older ShapeNet version)
            pass

    # Handle double nesting if present
    if not category_path.exists():
         category_path = SHAPENET_ROOT / category_id / category_id
    
    if not category_path.exists():
        print(f"Category {category_id} not found at {category_path}")
        return []
        
    print(f"Scanning {category_path}...")
    models = []
    # Walk is fast enough for 1000 files
    for root, _, files in os.walk(category_path):
        for f in files:
            if f.endswith('.obj') or f.endswith('.ply'):
                models.append(Path(root) / f)
    return models

def main():
    print(f"--- Point Cloud Precomputation Benchmark ---")
    print(f"Source: {SHAPENET_ROOT}")
    print(f"Target: {OUTPUT_ROOT}")
    print(f"Workers: {MAX_WORKERS}")
    
    # 1. Discovery
    files = get_models(TEST_CATEGORY)
    n_files = len(files)
    if n_files == 0:
        print("No models found. Check your dataset path.")
        return

    print(f"Found {n_files} models in category {TEST_CATEGORY}.")
    
    # Prepare tasks
    # We want to mirror the folder structure:
    # Source: .../ShapeNet/04401088/model_id/model_normalized.obj
    # Dest:   .../ShapeNet_8192/04401088/model_id.npy
    
    tasks = []
    for f in files:
        # Extract model ID (parent folder name usually)
        # Structure assumption: category/model_id/models/model_normalized.obj 
        # or category/model_id/model_normalized.obj
        
        # Robust way: relative path from category root
        try:
            # Find the part of path after the category ID
            parts = f.parts
            if TEST_CATEGORY in parts:
                idx = parts.index(TEST_CATEGORY)
                # content after category e.g. ("model_id", "model_normalized.obj")
                rel_parts = parts[idx+1:] 
                # We usually just want the model ID. Let's start the file name with model ID.
                if len(rel_parts) >= 1:
                    model_id = rel_parts[0]
                    save_path = OUTPUT_ROOT / TEST_CATEGORY / f"{model_id}.npy"
                    tasks.append((f, save_path))
            else:
                # Fallback
                save_path = OUTPUT_ROOT / TEST_CATEGORY / f"{f.parent.name}.npy"
                tasks.append((f, save_path))
        except ValueError:
             continue

    # 2. Execution
    print(f"Starting processing of {len(tasks)} models...")
    t_start = time.time()
    
    success_count = 0
    error_count = 0
    skipped_count = 0
    
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        future_to_file = {
            executor.submit(process_single_model, src, dst): src 
            for src, dst in tasks
        }
        
        # Process as they complete
        for future in tqdm(as_completed(future_to_file), total=len(tasks), unit="model"):
            result = future.result()
            if result == "success":
                success_count += 1
            elif result == "skipped":
                skipped_count += 1
            else:
                error_count += 1
                # failures are expected for corrupt meshes
                
    t_total = time.time() - t_start
    
    # 3. Analysis & Extrapolation
    print(f"\n--- Results ---")
    print(f"Time Taken: {t_total:.2f} seconds")
    print(f"Processed:  {success_count}")
    print(f"Skipped:    {skipped_count}")
    print(f"Errors:     {error_count}")
    
    # Avoid div by zero
    total_processed = success_count + error_count
    if total_processed > 0:
        avg_time = t_total / total_processed
        throughput = total_processed / t_total
        
        print(f"\nAverage Time per Model: {avg_time*1000:.1f} ms")
        print(f"Throughput: {throughput:.1f} models/sec")
        
        # Extrapolation
        total_shapenet_approx = 51300
        est_seconds = total_shapenet_approx / throughput
        est_minutes = est_seconds / 60
        
        print(f"\n--- Estimation for Full ShapeNet ({total_shapenet_approx} models) ---")
        print(f"Estimated Time: {est_minutes:.1f} minutes")
    else:
        print("Nothing processed, cannot estimate.")

    # Save summary
    summary_file = os.path.join(output_dir, "09_benchmark.txt")
    os.makedirs(output_dir, exist_ok=True)
    with open(summary_file, "w") as f:
        f.write(f"Time Taken: {t_total:.2f} seconds\n")
        f.write(f"Processed:  {success_count}\n")
        f.write(f"Skipped:    {skipped_count}\n")
        f.write(f"Errors:     {error_count}\n")
        if total_processed > 0:
            f.write(f"Average Time per Model: {avg_time*1000:.1f} ms\n")
            f.write(f"Throughput: {throughput:.1f} models/sec\n")
            f.write(f"Estimated Time for 51k models: {est_minutes:.1f} minutes\n")
    print(f"Benchmark results saved to {summary_file}")

if __name__ == "__main__":
    # Windows/WSL multiprocessing safeguard
    main()
