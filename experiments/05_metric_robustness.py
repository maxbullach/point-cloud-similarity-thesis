# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 05: Metric Robustness

Basic Idea:
Test robustness of metrics. Evaluate if metrics remain constant for the same point cloud across different runs and how they change for differently sampled point clouds of the same object.

Questions:
1. Do metrics remain constant for the same point cloud across different runs?
2. How much do metrics change for the same object but differently sampled point clouds?
3. Which metrics are more robust to sampling variations?
4. Are the metrics correct for specific edge cases (e.g., identical point clouds, completely different point clouds, very sparse/dense clouds)?
"""

import sys
import os
import numpy as np
import trimesh
import pandas as pd
from tqdm import tqdm

# Add parent directory to path to access src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.sampling import uniform_sampling
from src.metrics.geometric import METRIC_REGISTRY

def get_test_mesh():
    """Genearte a simple unit sphere mesh for testing."""
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    return mesh

def test_metric_determinism(metrics, p1, p2, n_runs=10):
    """
    Question 1: Do metrics remain constant for the same point cloud across different runs?
    """
    print("\n--- Test 1: Metric Determinism (Same Point Clouds) ---")
    results = {name: [] for name in metrics.keys()}
    
    for _ in tqdm(range(n_runs), desc="Determinism Runs"):
        for name, func in metrics.items():
            try:
                val = func(p1, p2)
                results[name].append(val)
            except Exception as e:
                print(f"Error in {name}: {e}")
                results[name].append(np.nan)
    
    summary = []
    for name, values in results.items():
        vals = np.array(values)
        summary.append({
            "Metric": name,
            "Mean": np.mean(vals),
            "Std": np.std(vals),
            "Min": np.min(vals),
            "Max": np.max(vals),
            "Deterministic": np.std(vals) < 1e-9
        })
    
    df = pd.DataFrame(summary)
    print(df)
    return df

def test_sampling_robustness(metrics, mesh, n_points=1024, n_trials=20):
    """
    Question 2: How much do metrics change for the same object but differently sampled point clouds?
    Question 3: Which metrics are more robust to sampling variations?
    """
    print(f"\n--- Test 2: Sampling Robustness ({n_trials} trials) ---")
    results = {name: [] for name in metrics.keys()}

    for _ in tqdm(range(n_trials), desc="Sampling Trials"):
        # Sample two different point clouds from the SAME mesh
        # Because uniform_sampling is stochastic, these will be different sets of points
        p1 = uniform_sampling(mesh, n_points)
        p2 = uniform_sampling(mesh, n_points)
        
        for name, func in metrics.items():
            try:
                val = func(p1, p2)
                results[name].append(val)
            except Exception as e:
                print(f"Error in {name}: {e}")
                results[name].append(np.nan)

    summary = []
    for name, values in results.items():
        vals = np.array(values)
        summary.append({
            "Metric": name,
            "Mean Distance": np.mean(vals),
            "Std Dev (Robustness)": np.std(vals),
            "CV (%)": (np.std(vals) / np.mean(vals)) * 100 if np.mean(vals) != 0 else 0
        })
        
    df = pd.DataFrame(summary)
    print(df)
    return df

def test_edge_cases(metrics, p1):
    """
    Question 4: Are the metrics correct for specific edge cases?
    """
    print("\n--- Test 3: Edge Cases ---")
    results = []

    # Case 1: Identical Point Clouds
    # For any distance metric, d(x, x) should be 0
    for name, func in metrics.items():
        try:
            val = func(p1, p1)
            results.append({
                "Case": "Identical (d(P,P))", 
                "Metric": name, 
                "Value": val, 
                "Expected": 0.0,
                "Pass": np.isclose(val, 0.0, atol=1e-6)
            })
        except Exception as e:
            results.append({
                "Case": "Identical (d(P,P))", 
                "Metric": name, 
                "Value": np.nan, 
                "Expected": 0.0,
                "Pass": False,
                "Error": str(e)
            })

    # Case 2: Scaled Point Cloud (Shifted far away)
    # p2 = p1 + [100, 100, 100]
    p_shift = p1 + 100.0
    for name, func in metrics.items():
        try:
            val = func(p1, p_shift)
            results.append({
                "Case": "Shifted (+100)", 
                "Metric": name, 
                "Value": val, 
                "Expected": ">0",
                "Pass": val > 1.0 # arbitrary threshold
            })
        except Exception as e:
            results.append({
                 "Case": "Shifted (+100)", 
                "Metric": name, 
                "Value": np.nan, 
                "Expected": ">0",
                "Pass": False,
                "Error": str(e)
            })
            
    df = pd.DataFrame(results)
    print(df)
    return df

def main():
    # Setup
    mesh = get_test_mesh()
    n_points = 1024
    
    # Generate fixed point clouds for Determinism test
    print("Generating base point clouds...")
    p1 = uniform_sampling(mesh, n_points)
    p2 = uniform_sampling(mesh, n_points) # p2 is different sample from same mesh

    # Use all available metrics
    metrics = METRIC_REGISTRY
    print(f"Testing Metrics: {list(metrics.keys())}")

    # 1. Determinism
    df_det = test_metric_determinism(metrics, p1, p2, n_runs=10)
    
    # 2. Sampling Robustness
    df_rob = test_sampling_robustness(metrics, mesh, n_points=n_points, n_trials=20)
    
    # 3. Edge Cases
    df_edge = test_edge_cases(metrics, p1)

    # Save results
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '..', 'results', '05')
    os.makedirs(output_dir, exist_ok=True)
    
    df_det.to_csv(os.path.join(output_dir, "05_determinism.csv"), index=False)
    df_rob.to_csv(os.path.join(output_dir, "05_robustness.csv"), index=False)
    df_edge.to_csv(os.path.join(output_dir, "05_edge_cases.csv"), index=False)
    print(f"\nResults saved to {output_dir}")

if __name__ == "__main__":
    main()
