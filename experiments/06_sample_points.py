# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 06: Sample Points

Basic Idea:
Determine optimal number of points to sample from each model to maximize metric quality and minimize variance.
Should probably try [256, 1024, 4096, 16384, 32768, 65536] points.

Questions:
1. How many points maximize metric quality/minimize variance?
2. How much computation overhead is added by increasing point count?
"""

import sys
import os
import time
import numpy as np
import pandas as pd
import trimesh
import open3d as o3d
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import SHAPENET_ROOT
from src.sampling import uniform_sampling
# We import the metric to test its speed/validity, but for large N we might need an optimized version
from src.metrics.geometric import chamfer_distance as naive_chamfer_distance

def get_test_meshes():
    """
    Returns a list of trimesh objects. 
    Tries to load from ShapeNet if available, otherwise creates synthetic meshes.
    Returns: (name, mesh) tuples
    """
    meshes = []
    
    # 1. Synthetic Data (Always available)
    print("Generating synthetic meshes...")
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    cube = trimesh.creation.box(extents=(1.5, 1.5, 1.5))
    meshes.append(("Synthetic_Sphere", sphere))
    meshes.append(("Synthetic_Cube", cube))
    
    # 2. Real Data (if configured)
    if SHAPENET_ROOT and os.path.exists(SHAPENET_ROOT):
        print(f"Searching for meshes in {SHAPENET_ROOT}...")
        # Just grab the first valid obj/off file found
        count = 0
        for root, dirs, files in os.walk(SHAPENET_ROOT):
            for f in files:
                if f.endswith('.obj') or f.endswith('.off'):
                    full_path = os.path.join(root, f)
                    try:
                        m = trimesh.load(full_path, force='mesh')
                        # Simple cleanup
                        if isinstance(m, trimesh.Scene):
                            if len(m.geometry) > 0:
                                m = list(m.geometry.values())[0]
                            else:
                                continue
                        
                        meshes.append((f"ShapeNet_{f}", m))
                        count += 1
                        if count >= 2: # Get 2 real meshes
                            return meshes
                    except Exception as e:
                        print(f"Failed to load {full_path}: {e}")
            if count >= 2: break
    
    return meshes

def efficient_chamfer_distance(p1, p2):
    """
    Efficient Chamfer Distance using Open3D (avoiding O(N^2) memory of scipy cdist).
    """
    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(p1)
    
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(p2)
    
    # dist1: for each point in p1, distance to nearest neighbor in p2
    dist1 = pcd1.compute_point_cloud_distance(pcd2)
    dist1 = np.asarray(dist1)
    
    # dist2: for each point in p2, distance to nearest neighbor in p1
    dist2 = pcd2.compute_point_cloud_distance(pcd1)
    dist2 = np.asarray(dist2)
    
    return np.mean(dist1) + np.mean(dist2)

def main():
    # Configuration
    POINT_COUNTS = [256, 1024, 4096, 8192, 16384, 32768, 65536]
    ITERATIONS = 5 # Number of times to resample to measure variance
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '..', 'results', '06')
    os.makedirs(output_dir, exist_ok=True)
    
    OUTPUT_FILE = os.path.join(output_dir, '06_sample_points_results.csv')
    
    meshes = get_test_meshes()
    print(f"\nRunning experiments on {len(meshes)} meshes: {[n for n, _ in meshes]}")
    
    results = []
    
    for count in POINT_COUNTS:
        print(f"\nTesting Point Count: {count}")
        
        # 1. Variance Analysis (Self-Consistency)
        # Sample the SAME mesh multiple times and compare them against each other
        for name, mesh in meshes:
            print(f"  Processing {name}...")
            
            samples = []
            sampling_times = []
            
            # Generate samples
            for _ in range(ITERATIONS):
                start_t = time.time()
                # Use uniform sampling as default
                pts = uniform_sampling(mesh, n_points=count)
                end_t = time.time()
                samples.append(pts)
                sampling_times.append(end_t - start_t)
            
            avg_sampling_time = np.mean(sampling_times)
            
            # Compute Pairwise Chamfer Distances between samples
            # This measures how much the discrete representation varies naturally
            distances = []
            calc_times = []
            
            # Compare sample i with sample i+1 (or all pairs)
            # Let's do all unique pairs to get good stats
            for i in range(len(samples)):
                for j in range(i + 1, len(samples)):
                    start_t = time.time()
                    if count > 4096:
                        d = efficient_chamfer_distance(samples[i], samples[j])
                    else:
                        d = naive_chamfer_distance(samples[i], samples[j])
                    end_t = time.time()
                    
                    distances.append(d)
                    calc_times.append(end_t - start_t)
            
            mean_self_dist = np.mean(distances)
            std_self_dist = np.std(distances)
            avg_calc_time = np.mean(calc_times)
            
            results.append({
                "PointCount": count,
                "Mesh": name,
                "Metric": "Self-Chamfer (Variance)",
                "MeanDistance": mean_self_dist,
                "StdDevDistance": std_self_dist,
                "SamplingTime": avg_sampling_time,
                "CalcTime": avg_calc_time,
                "Notes": f"Avg over {len(distances)} pairs"
            })
            
    # 2. Convergence Analysis (Distinguishability under resolution)
    # Check distance between two DIFFERENT meshes as N increases
    if len(meshes) >= 2:
        print("\nRunning Convergence Test (Mesh 1 vs Mesh 2)...")
        m1_name, m1 = meshes[0]
        m2_name, m2 = meshes[1]
        
        for count in POINT_COUNTS:
            # We take one representative sample set (or average multiple)
            # Let's average 3 runs
            cross_distances = []
            for _ in range(3):
                p1 = uniform_sampling(m1, n_points=count)
                p2 = uniform_sampling(m2, n_points=count)
                
                if count > 4096:
                    d = efficient_chamfer_distance(p1, p2)
                else:
                    d = naive_chamfer_distance(p1, p2)
                cross_distances.append(d)
            
            results.append({
                "PointCount": count,
                "Mesh": f"{m1_name} vs {m2_name}",
                "Metric": "Cross-Chamfer (Distance)",
                "MeanDistance": np.mean(cross_distances),
                "StdDevDistance": np.std(cross_distances),
                "SamplingTime": 0, # Already logged above
                "CalcTime": 0,     # Already logged generally above
                "Notes": "Distance between different objects"
            })

    # Save Results
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nResults saved to {OUTPUT_FILE}")
    print("\nSummary:")
    print(df.groupby(["PointCount", "Metric"])[["MeanDistance", "CalcTime"]].mean())

if __name__ == "__main__":
    main()

