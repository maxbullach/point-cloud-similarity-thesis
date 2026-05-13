# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 25: Precompute Point Clouds (FPS Strategy)

Description:
Precomputes point clouds (4096 points) for the ENTIRE ShapeNet dataset.
Strategy:
1. Oversample to 32,768 points using Uniform Surface Sampling.
2. Downsample to 4,096 points using Farthest Point Sampling.

- Autoscan categories (zip or folder).
- Unzip on demand.
- Parallel processing.
- Resumable (skips existing output).

Output:
Saves .npy files to data/ShapeNet_4096_FPS/
"""

import sys
import os
import time
import zipfile
import shutil
import numpy as np
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import SHAPENET_ROOT
from src.data_loader import load_mesh
from src.sampling import uniform_sampling, farthest_point_sampling

# --- Configuration ---
TARGET_POINTS = 4096
OVERSAMPLING_FACTOR = 8
POOL_SIZE = TARGET_POINTS * OVERSAMPLING_FACTOR # 32768
OUTPUT_ROOT = Path("data/ShapeNet_4096_FPS")
MAX_WORKERS = os.cpu_count() # Use all available cores
# ---------------------

def process_single_model(model_path, category_id, output_root=OUTPUT_ROOT):
    """
    Worker function to load, sample, and save one model.
    """
    try:
        # Determine output path
        # Expected model_path: .../category/model_id/models/model_normalized.obj
        # Desired output: output_root/category/model_id.npy
        
        parts = model_path.parts
        
        # Find the category ID in the path
        # Issue: If path is .../04379243/04379243/model_id/..., index() picks the first one.
        # We need to skip any subsequent category_ids.
        
        try:
            # Find all indices where category_id appears
            indices = [i for i, part in enumerate(parts) if part == category_id]
            if not indices:
                 return f"skipped_path_issue (no cat id): {model_path}"
            
            # Use the LAST occurrence of the category ID as the anchor
            # Usually the structure is root/cat/model or root/cat/cat/model
            anchor_idx = indices[-1]
            
            if len(parts) > anchor_idx + 1:
                model_id = parts[anchor_idx+1]
                # Double check: model_id should not be 'models' or 'model_normalized.obj'
                if model_id == 'models' or model_id.endswith('.obj'):
                     # This implies structure like .../cat/models/file.obj (rare but possible)
                     # In this case, parent folder name might be model ID? 
                     # Or maybe we just use the stem of the parent?
                     model_id = model_path.parent.parent.name
            else:
                 return f"skipped_path_issue (end of path): {model_path}"
                 
        except ValueError:
            return f"skipped_path_issue: {model_path}"
            
        output_path = output_root / category_id / f"{model_id}.npy"

        if output_path.exists():
            return "skipped_exists"

        # 1. Load
        mesh = load_mesh(model_path, verbose=False)
        if mesh is None or not hasattr(mesh, 'vertices') or len(mesh.vertices) == 0:
             return f"error_empty_mesh: {model_path}"
        
        # 2. Sample (Stage 1: USS)
        # Trimesh can fail sometimes on bad geometry, so we wrap it
        points_pool = uniform_sampling(mesh, n_points=POOL_SIZE)
        
        if len(points_pool) < POOL_SIZE:
             # simple pad if needed, or just accept it (for very simple shapes)
             pass

        # 3. Downsample (Stage 2: FPS)
        if len(points_pool) > TARGET_POINTS:
            points_final = farthest_point_sampling(points_pool, n_points=TARGET_POINTS)
        else:
            points_final = points_pool

        # 4. Save
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, points_final.astype(np.float32))
        
        return "success"
    except Exception as e:
        return f"error: {str(e)}"

def get_all_categories():
    """Returns a list of category IDs found in SHAPENET_ROOT (zips or folders)."""
    if SHAPENET_ROOT is None:
        return []
        
    categories = set()
    for item in os.listdir(SHAPENET_ROOT):
        # Look for 02691156 or 02691156.zip
        # ShapeNet IDs are numeric strings
        name = item.replace(".zip", "")
        if name.isdigit() and len(name) > 5: # simple heuristic
            categories.add(name)
            
    return sorted(list(categories))

def process_category(category_id):
    """Unzips (if needed) and returns list of model paths for a category."""
    category_path = SHAPENET_ROOT / category_id
    zip_path = SHAPENET_ROOT / f"{category_id}.zip"
    
    # 1. Unzip if folder missing but zip exists
    if not category_path.exists() and zip_path.exists():
        print(f"\n📂 Unzipping {category_id}...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(SHAPENET_ROOT)
        except zipfile.BadZipFile:
            print(f"❌ Error: {zip_path} is corrupt.")
            return []

    # 2. Locate folder (handle nesting)
    if not category_path.exists():
        # Maybe it extracted to a nested folder?
        # Sometimes zips contain ID/ID/... 
        # But usually extractall puts it in root/ID
        pass 
        
    final_path = category_path
    if (final_path / category_id).exists():
        final_path = final_path / category_id
        
    if not final_path.exists():
        print(f"⚠️  Could not find extracted folder for {category_id}")
        return []

    # 3. Collect models
    models = []
    # Using walk
    for root, _, files in os.walk(final_path):
        for f in files:
            if f.endswith('.obj') or f.endswith('.ply'):
                models.append(Path(root) / f)
                
    return models

def main():
    print("========================================")
    print("   FULL SHAPENET DATASET PRECOMPUTE (FPS)")
    print("========================================")
    
    categories = get_all_categories()
    print(f"Found {len(categories)} categories: {categories}")
    
    total_models_overall = 0
    total_success = 0
    total_skipped = 0
    total_errors = 0
    
    # Process one category at a time to manage disk space/focus
    for category_id in categories:
        print(f"\n[{category_id}] Processing...")
        
        model_paths = process_category(category_id)
        n_models = len(model_paths)
        if n_models == 0:
            continue
            
        print(f"  Found {n_models} models. Launching workers ({MAX_WORKERS} cores)...")
        print(f"  Configuration: Oversample {POOL_SIZE} -> Downsample {TARGET_POINTS} (FPS)")
        
        tasks = []
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_model = {
                executor.submit(process_single_model, m, category_id): m
                for m in model_paths
            }
            
            pbar = tqdm(as_completed(future_to_model), total=n_models, 
                       desc=f"  {category_id}", unit="model")
            
            cat_success = 0
            cat_skipped = 0
            cat_errors = 0
            
            for future in pbar:
                res = future.result()
                if res == "success":
                    cat_success += 1
                elif res == "skipped_exists":
                    cat_skipped += 1
                elif res.startswith("error"):
                    if cat_errors == 0:
                        tqdm.write(f"First Error in {category_id}: {res}")
                    cat_errors += 1
                elif res.startswith("skipped"):
                    if cat_skipped == 0 and "exists" not in res:
                         tqdm.write(f"First Skip in {category_id}: {res}")
                    cat_skipped += 1
            
            total_models_overall += n_models
            total_success += cat_success
            total_skipped += cat_skipped
            total_errors += cat_errors
            
            print(f"  -> Done. New: {cat_success}, Skipped: {cat_skipped}, Errors: {cat_errors}")
            
    print("\n========================================")
    print("   PROCESSING COMPLETE")
    print(f"   Total Success: {total_success}")
    print(f"   Total Skipped: {total_skipped}")
    print(f"   Total Errors:  {total_errors}")
    print("========================================")
    # Save statistics to results
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, '..', 'results', '25')
    os.makedirs(results_dir, exist_ok=True)
    
    stats_file = os.path.join(results_dir, '25_precompute_fps_stats.txt')
    with open(stats_file, 'w') as f:
        f.write("Precompute Statistics (FPS)\n")
        f.write("===========================\n")
        f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Parameters: Target={TARGET_POINTS}, Pool={POOL_SIZE} (k={OVERSAMPLING_FACTOR})\n")
        f.write(f"Total Success: {total_success}\n")
        f.write(f"Total Skipped: {total_skipped}\n")
        f.write(f"Total Errors:  {total_errors}\n")
        f.write(f"Output Location: {os.path.abspath(OUTPUT_ROOT)}\n")
        
    print(f"Statistics saved to {stats_file}")
if __name__ == "__main__":
    main()
