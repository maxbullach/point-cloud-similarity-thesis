# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 24: Farthest Point Sampling Revisited

Basic Idea:
Evaluate the trade-off between sampling quality (geometric stability) and computational cost (runtime) 
when using pure Uniform Surface Sampling (USS) versus Oversampling + Farthest Point Sampling (FPS).

Questions:
1. Does oversampling with FPS provide enough geometric stability to justify the O(N^2) cost?
2. What is the optimal oversampling ratio (k) for typical point counts (1024-8192)?

Parameters:
- Target Points (N_target): [1024, 2048, 4096, 8192]
- Oversampling Ratios (k): [1, 2, 4, 8, 16]
"""

import sys
import os
import time
import numpy as np
import pandas as pd
import torch
import trimesh
import matplotlib
matplotlib.use('Agg') # For headless environments
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import LogLocator, ScalarFormatter
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Apply thesis style
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from thesis_style import apply_thesis_style, FIGSIZE, sweep_colors
apply_thesis_style()

from src.config import SHAPENET_ROOT
from src.sampling import uniform_sampling, farthest_point_sampling
from src.metrics.geometric import chamfer_distance_torch

# --- Constants ---
PARAMS_N_TARGET = [1024, 2048, 4096, 8192]
PARAMS_K_RATIO = [1, 2, 4, 8, 16]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', '24')

def get_test_meshes(limit=10):
    """
    Returns a list of (name, mesh) tuples. 
    Tries to load from ShapeNet if available, otherwise creates synthetic meshes.
    """
    meshes = []
    
    # 1. Synthetic Data (Baseline)
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    meshes.append(("Synthetic_Sphere", sphere))
    
    # 2. Real Data
    if SHAPENET_ROOT and os.path.exists(SHAPENET_ROOT):
        print(f"Searching for meshes in {SHAPENET_ROOT}...")
        count = 0
        for root, dirs, files in os.walk(SHAPENET_ROOT):
            for f in files:
                if f.endswith('.obj') or f.endswith('.off'):
                    full_path = os.path.join(root, f)
                    try:
                        m = trimesh.load(full_path, force='mesh')
                        if isinstance(m, trimesh.Scene):
                            if len(m.geometry) > 0:
                                m = list(m.geometry.values())[0]
                            else:
                                continue
                        
                        meshes.append((f"ShapeNet_{f}", m))
                        count += 1
                        if count >= limit: 
                            return meshes
                    except Exception as e:
                        print(f"Failed to load {full_path}: {e}")
            if count >= limit: break
    
    return meshes

def generate_sample(mesh, n_target, k):
    """
    Generates a point cloud from the mesh using USS + FPS strategy.
    Returns: (points, runtime_seconds)
    """
    start_time = time.perf_counter()
    
    n_pool = n_target * k
    
    # Step 1: Uniform Surface Sampling (USS)
    # We sample N_pool points
    points_pool = uniform_sampling(mesh, n_points=n_pool)
    
    # Step 2: Farthest Point Sampling (FPS) - only if k > 1
    if k > 1:
        points_final = farthest_point_sampling(points_pool, n_points=n_target)
    else:
        points_final = points_pool
        
    end_time = time.perf_counter()
    return points_final, end_time - start_time

def compute_stability(mesh, n_target, k):
    """
    Computes stability metric (CD between two independent runs).
    Returns: (chamfer_dist, mean_runtime)
    """
    # Run 1
    p1, t1 = generate_sample(mesh, n_target, k)
    
    # Run 2
    p2, t2 = generate_sample(mesh, n_target, k)
    
    # Convert to Tensor and move to GPU
    t_p1 = torch.from_numpy(p1).float().to(DEVICE).unsqueeze(0) # (1, N, 3)
    t_p2 = torch.from_numpy(p2).float().to(DEVICE).unsqueeze(0) # (1, N, 3)
    
    # Compute CD
    with torch.no_grad():
        cd = chamfer_distance_torch(t_p1, t_p2).item()
        
    return cd, (t1 + t2) / 2.0

def generate_plots(df):
    """Generates the requested plots."""
    
    # Plot A: Stability (CD vs k)
    fig, ax = plt.subplots(figsize=FIGSIZE["standard"])
    n_targets = sorted(df["N_Target"].unique())
    colors = sweep_colors(len(n_targets))
    for i, n_target in enumerate(n_targets):
        subset = df[df["N_Target"] == n_target]
        agg = (
            subset.groupby("Ratio_k", as_index=False)["Stability_CD"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .rename(
                columns={
                    "mean": "Stability_CD_mean",
                    "std": "Stability_CD_std",
                    "count": "Stability_CD_count",
                }
            )
            .sort_values("Ratio_k")
        )
        y = agg["Stability_CD_mean"].to_numpy(dtype=float)
        y_std = agg["Stability_CD_std"].fillna(0.0).to_numpy(dtype=float)
        y_count = agg["Stability_CD_count"].to_numpy(dtype=float)
        y_sem = y_std / np.sqrt(np.clip(y_count, a_min=1.0, a_max=None))
        x = agg["Ratio_k"].to_numpy(dtype=float)
        ax.plot(
            x,
            y,
            marker="o",
            label=f"N={n_target}",
            color=colors[i],
            linewidth=2.0,
            markersize=7,
        )
        # Show uncertainty via dashed mean +- SEM bounds (no filled area).
        y_lower = np.clip(y - y_sem, a_min=1e-8, a_max=None)
        y_upper = y + y_sem
        ax.plot(
            x,
            y_lower,
            color=colors[i],
            linestyle="--",
            linewidth=1.1,
            alpha=0.5,
        )
        ax.plot(
            x,
            y_upper,
            color=colors[i],
            linestyle="--",
            linewidth=1.1,
            alpha=0.5,
        )
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(PARAMS_K_RATIO)
    ax.set_xticklabels(PARAMS_K_RATIO)
    ax.set_xlabel("Oversampling Ratio (k)", fontsize=13)
    ax.set_ylabel("Self-Chamfer-Distance", fontsize=13)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "Plot_A_Stability.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    # Plot B: Cost (Runtime vs k)
    fig, ax = plt.subplots(figsize=FIGSIZE["standard"])
    df_clean = df[df["Runtime_sec"] > 0]
    for i, n_target in enumerate(n_targets):
        subset = df_clean[df_clean["N_Target"] == n_target].sort_values("Ratio_k")
        ax.plot(subset["Ratio_k"], subset["Runtime_sec"], marker="s", label=f"N={n_target}",
                color=colors[i], linewidth=2.0, markersize=7)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(PARAMS_K_RATIO)
    ax.set_xticklabels(PARAMS_K_RATIO)
    ax.set_title("Computational Cost vs Oversampling Ratio", fontsize=14)
    ax.set_xlabel("Oversampling Ratio (k)", fontsize=13)
    ax.set_ylabel("Runtime (seconds) - Log Scale", fontsize=13)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "Plot_B_Cost.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    # Plot C: Trade-off (Stability vs Runtime)
    plt.figure(figsize=(10, 6))
    df_clean_c = df[df["Runtime_sec"] > 0]
    sns.scatterplot(data=df_clean_c, x="Runtime_sec", y="Stability_CD", hue="N_Target", style="Ratio_k", s=100, palette="viridis")
    plt.xscale('log')
    plt.yscale('log')
    
    # Format Y axis to non-scientific
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    ax = plt.gca()
    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)
    ax.yaxis.set_minor_formatter(NullFormatter()) # Disable minor tick labels to prevent crowding
    
    plt.title("Stability-Runtime Trade-off for Farthest Point Sampling")
    plt.xlabel("Sampling Runtime $t$ [s]")
    plt.ylabel("Mean Self-Chamfer Distance (Stability Error)")

    plt.savefig(os.path.join(RESULTS_DIR, "Plot_C_Tradeoff.png"))
    plt.close()

    # Plot D: Aggregated Trade-off
    plt.figure(figsize=(10, 6))
    
    # Aggregate data
    df_agg = df[df["Runtime_sec"] > 0].groupby(['N_Target', 'Ratio_k']).agg({
        'Runtime_sec': 'mean',
        'Stability_CD': 'mean'
    }).reset_index()

    # Rename columns for nicer legend
    df_agg.rename(columns={'N_Target': '$N_{points}$', 'Ratio_k': '$k$ (Oversampling Faktor)'}, inplace=True)
    
    # Use 'mako' palette to avoid bright yellow
    custom_palette = "flare"

    # Draw lines first (so they are behind markers)
    sns.lineplot(data=df_agg, x="Runtime_sec", y="Stability_CD", hue="$N_{points}$", 
                 palette=custom_palette, legend=False, zorder=1)

    # Draw markers
    sns.scatterplot(data=df_agg, x="Runtime_sec", y="Stability_CD", hue="$N_{points}$", 
                    style="$k$ (Oversampling Faktor)", s=100, palette=custom_palette, zorder=2)
    plt.xscale('log')
    plt.yscale('log')
    
    # Format Y axis to non-scientific
    from matplotlib.ticker import ScalarFormatter, NullFormatter, LogLocator
    ax = plt.gca()
    
    formatter_d = ScalarFormatter()
    formatter_d.set_scientific(False)
    
    ax.yaxis.set_major_formatter(formatter_d)
    ax.yaxis.set_minor_formatter(formatter_d)
    
    # Explicitly set locators to ensure 0.01, 0.02, 0.03... are ticked
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=12))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=12))
    
    # Enable horizontal grid lines for all ticks
    ax.grid(True, which="both", axis="y", alpha=0.5)

    plt.title("Stability-Runtime Trade-off for Farthest Point Sampling (Aggregated)")
    plt.xlabel("Sampling Runtime $t$ [s]")
    plt.ylabel("Mean Self-Chamfer Distance (Stability Error)")

    plt.savefig(os.path.join(RESULTS_DIR, "Plot_D_Tradeoff_Aggregated.png"))
    plt.close()

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Running Experiment 24 on {DEVICE}...")
    
    meshes = get_test_meshes(limit=10) # 10-20 objects
    print(f"Loaded {len(meshes)} meshes.")
    
    results = []
    
    total_iterations = len(meshes) * len(PARAMS_N_TARGET) * len(PARAMS_K_RATIO)
    pbar = tqdm(total=total_iterations, desc="Grid Search")
    
    for name, mesh in meshes:
        for n_target in PARAMS_N_TARGET:
            for k in PARAMS_K_RATIO:
                try:
                    cd, runtime = compute_stability(mesh, n_target, k)
                    
                    results.append({
                        "Mesh": name,
                        "N_Target": n_target,
                        "Ratio_k": k,
                        "N_Pool": n_target * k,
                        "Stability_CD": cd,
                        "Runtime_sec": runtime
                    })
                except Exception as e:
                    print(f"Error processing {name} N={n_target} k={k}: {e}")
                
                pbar.update(1)
                
    pbar.close()
    
    # Save Data
    df = pd.DataFrame(results)
    csv_path = os.path.join(RESULTS_DIR, "experiment_24_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")
    
    # Visualization
    print("Generating plots...")
    generate_plots(df)
    print(f"Plots saved to {RESULTS_DIR}")

if __name__ == "__main__":
    main()
