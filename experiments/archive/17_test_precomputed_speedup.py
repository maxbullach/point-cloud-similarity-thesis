# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 17: Speedup Benchmark (Precomputed vs Raw)

Description:
Quantifies the performance gain of using precomputed .npy point clouds 
versus loading and sampling raw .obj meshes on the fly.
Metric: Time to load 2 models and compute Chamfer Distance.
"""

import sys
import os
import time
import matplotlib
import numpy as np
import pandas as pd
# Fix for "qt.qpa.plugin" error on headless linux
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Apply thesis style
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from thesis_style import apply_thesis_style, FIGSIZE, METRIC_COLORS
apply_thesis_style()

from src.data_loader import load_mesh, load_precomputed_point_cloud
from src.sampling import uniform_sampling
from src.metrics.geometric import chamfer_distance
from src.config import SHAPENET_ROOT

# --- Configuration ---
TEST_CATEGORY = "04379243" # Tables
NUM_PAIRS = 50              # Number of distance calculations to benchmark
script_dir = os.path.dirname(os.path.abspath(__file__))
PRECOMPUTE_DIR = os.path.join(script_dir, '..', 'data', 'ShapeNet_8192_point_samples')
OUTPUT_DIR = os.path.join(script_dir, '..', 'results', '17')
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ---------------------

def get_test_pairs(category_id, n_pairs):
    """Get list of (model_id_A, model_id_B) tuples."""
    cat_dir = Path(PRECOMPUTE_DIR) / category_id
    if not cat_dir.exists():
        raise FileNotFoundError(f"Run Experiment 16 first! No precomputed data for {category_id}")
    
    files = list(cat_dir.glob("*.npy"))
    ids = [f.stem for f in files]
    
    if len(ids) < 2:
        raise ValueError("Not enough models.")
        
    pairs = []
    for _ in range(n_pairs):
        a, b = np.random.choice(ids, 2, replace=False)
        pairs.append((a, b))
    return pairs

def find_obj_path(model_id, category_id):
    """Heuristic to find the original OBJ file."""
    # Try standard paths including nested folder structure
    
    # 1. Standard: .../Category/ModelID/models/model_normalized.obj
    p1 = SHAPENET_ROOT / category_id / model_id / "models" / "model_normalized.obj"
    if p1.exists(): return p1
    
    # 2. Nested Category: .../Category/Category/ModelID/models/model_normalized.obj
    p2 = SHAPENET_ROOT / category_id / category_id / model_id / "models" / "model_normalized.obj"
    if p2.exists(): return p2

    p3 = SHAPENET_ROOT / category_id / model_id / "model_normalized.obj"
    if p3.exists(): return p3
    
    return None

def find_windows_path(root, category_id, model_id):
    # Same logic but for a given root
    p1 = root / category_id / model_id / "models" / "model_normalized.obj"
    if p1.exists(): return p1
    
    p2 = root / category_id / category_id / model_id / "models" / "model_normalized.obj"
    if p2.exists(): return p2
    
    return None

def main():
    print("--- Experiment 17: Benchmark Precomputed vs Raw ---")
    
    try:
        pairs = get_test_pairs(TEST_CATEGORY, NUM_PAIRS)
    except Exception as e:
        print(f"Setup failed: {e}")
        return

    print(f"Benchmarking {NUM_PAIRS} calculations...")

    # --- 1. LEGACY WORKFLOW (Load OBJ + Sample + Compute) ---
    print("\nRunning Legacy Workflow (Raw OBJ)...")
    t_start = time.time()
    count = 0 
    for id_a, id_b in tqdm(pairs):
        # Find paths
        path_a = find_obj_path(id_a, TEST_CATEGORY)
        path_b = find_obj_path(id_b, TEST_CATEGORY)
        
        if path_a and path_b:
            # Load Mesh (Slow)
            mesh_a = load_mesh(path_a, verbose=False)
            mesh_b = load_mesh(path_b, verbose=False)
            
            # Sample (Slow)
            pc_a = uniform_sampling(mesh_a, 8192)
            pc_b = uniform_sampling(mesh_b, 8192)
            
            # Compute Metric
            _ = chamfer_distance(pc_a, pc_b)
            count += 1
            
    t_legacy = time.time() - t_start
    if count == 0:
        print("Legacy: No files found to process.")
        avg_legacy = float('inf')
    else:
        avg_legacy = t_legacy / count
        print(f"Legacy Total: {t_legacy:.2f}s | Avg: {avg_legacy*1000:.1f}ms per pair ({count} pairs)")

    # --- 2. WINDOWS MOUNT WORKFLOW (Raw OBJ from Mount) ---
    print("\nRunning Windows Mount Workflow (Raw OBJ from /mnt/c/)...")
    
    # Heuristic: Construct Windows Path equivalent
    # Assuming standard WSL mount: /home/max/.../data/ShapeNet -> /mnt/c/.../ShapeNet
    # We need to find where the Windows dataset lives.
    windows_roots = [
        "/mnt/c/Data/ShapeNet", 
        "/mnt/d/Data/ShapeNet", 
        "/mnt/c/Users/bulla/OneDrive/Obsidian/PointCloudSimilarity/data/ShapeNet"
    ] 
    
    win_root = None
    # 1. First, check if any of these hardcoded paths work
    for r in windows_roots:
        if os.path.exists(r):
            # Check if category exists deep inside or directly
            if (Path(r) / TEST_CATEGORY).exists():
                win_root = Path(r)
                break
            elif (Path(r).parent / TEST_CATEGORY).exists(): # Maybe slightly off
                 pass

    # 2. Heuristic fallback: if we are in WSL and SHAPENET_ROOT is local
    # Try to map /home/max/cloudcompare/data/ShapeNet -> /mnt/c/...
    if not win_root:
        # This is a bit hacky but might work if your project is in your windows user folder
        # e.g. /mnt/c/Users/max/project...
        pass
            
    if win_root:
        print(f"Found Windows Dataset at: {win_root}")
        t_start = time.time()
        win_count = 0
        for id_a, id_b in tqdm(pairs):
            # Manually construct paths to force loading from Windows
            path_a = find_windows_path(win_root, TEST_CATEGORY, id_a)
            path_b = find_windows_path(win_root, TEST_CATEGORY, id_b)
            
            if path_a and path_b:
                mesh_a = load_mesh(path_a, verbose=False)
                mesh_b = load_mesh(path_b, verbose=False)
                pc_a = uniform_sampling(mesh_a, 8192)
                pc_b = uniform_sampling(mesh_b, 8192)
                _ = chamfer_distance(pc_a, pc_b)
                win_count += 1
                
        t_windows = time.time() - t_start
        if win_count > 0:
            avg_windows = t_windows / win_count
            print(f"Windows Mount Total: {t_windows:.2f}s | Avg: {avg_windows*1000:.1f}ms per pair ({win_count} pairs)")
        else:
             print("Windows: No files found to process.")
             t_windows = 0
             avg_windows = float('inf')
    else:
        print("Skipping Windows test (DS not found on mount)")
        t_windows = 0
        avg_windows = 0

    # --- 3. OPTIMIZED WORKFLOW (Load NPY + Compute) ---
    print("\nRunning Optimized Workflow (Cached NPY)...")
    t_start = time.time()
    for id_a, id_b in tqdm(pairs):
        # Load NPY (Fast)
        # Note: load_precomputed_point_cloud returns None if missing, assumed present here
        pc_a = load_precomputed_point_cloud(id_a, TEST_CATEGORY, PRECOMPUTE_DIR)
        pc_b = load_precomputed_point_cloud(id_b, TEST_CATEGORY, PRECOMPUTE_DIR)
        
        if pc_a is not None and pc_b is not None:
            # Compute Metric
            _ = chamfer_distance(pc_a, pc_b)
            
    t_optim = time.time() - t_start
    avg_optim = t_optim / NUM_PAIRS
    print(f"Optimized Total: {t_optim:.2f}s | Avg: {avg_optim*1000:.1f}ms per pair")

    # --- RESULTS ---
    print(f"\n{'-'*40}")
    print(f"RESULTS SUMMARY")
    print(f"{'-'*40}")
    
    print(f"Legacy (Local OBJ): {avg_legacy*1000:.1f} ms/pair")
    if t_windows > 0:
        print(f"Windows Mount:      {avg_windows*1000:.1f} ms/pair")
    print(f"Optimized (NPY):    {avg_optim*1000:.1f} ms/pair")
    
    print(f"\nSPEEDUP vs Legacy:  {avg_legacy / avg_optim:.1f}x FASTER 🚀")
    if t_windows > 0:
        print(f"SPEEDUP vs Windows: {avg_windows / avg_optim:.1f}x FASTER 🚀🚀")

    # Save chart
    data = {
        'Workflow': ['Legacy (Local OBJ)', 'Optimized (NPY)'],
        'Time (s)': [t_legacy, t_optim],
        'Color': ['red', 'green']
    }
    
    if t_windows > 0:
        # Insert Windows in the middle
        data['Workflow'].insert(1, 'Windows Mount')
        data['Time (s)'].insert(1, t_windows)
        data['Color'].insert(1, 'orange')
        
    df = pd.DataFrame(data)
    
    fig, ax = plt.subplots(figsize=FIGSIZE["standard"])
    # Use semantic colors based on thesis style
    bar_colors = [METRIC_COLORS["CD"], METRIC_COLORS["EMD"], METRIC_COLORS["APML"]]
    bars = ax.bar(df['Workflow'], df['Time (s)'], color=bar_colors[:len(data['Workflow'])],
                  edgecolor='#CCCCCC', linewidth=0.5)
    
    # Add values on top
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.2f}s', va='bottom', ha='center', fontsize=10)

    ax.set_title(f"Time for {NUM_PAIRS} Chamfer Calculations", fontsize=14)
    ax.set_ylabel("Time (seconds)", fontsize=13)
    ax.set_xlabel("Workflow", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "17_speedup_benchmark.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {os.path.join(OUTPUT_DIR, '17_speedup_benchmark.png')}")

    # Save summary
    with open(os.path.join(OUTPUT_DIR, "17_benchmark.txt"), "w") as f:
        f.write(f"RESULTS SUMMARY ({NUM_PAIRS} pairs)\n")
        f.write(f"Legacy (Local OBJ): {avg_legacy*1000:.1f} ms/pair\n")
        if t_windows > 0:
            f.write(f"Windows Mount:      {avg_windows*1000:.1f} ms/pair\n")
        f.write(f"Optimized (NPY):    {avg_optim*1000:.1f} ms/pair\n")
        
        f.write(f"\nSPEEDUP vs Legacy:  {avg_legacy / avg_optim:.1f}x FASTER\n")
        if t_windows > 0:
            f.write(f"SPEEDUP vs Windows: {avg_windows / avg_optim:.1f}x FASTER\n")
            
    print(f"Summary saved to {os.path.join(OUTPUT_DIR, '17_benchmark.txt')}")

if __name__ == "__main__":
    main()