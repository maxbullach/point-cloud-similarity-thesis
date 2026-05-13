# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 29: Concept Talk Graphics Generation

Description:
Generates point clouds for a specific ShapeNet model (1d6faeb6d77d1f2cf95cd8df6bebbc3a)
to demonstrate the difference between sampling strategies for the Bachelor Thesis concept talk.

Generated Artifacts:
1. High-Res Uniform Sample (32,768 points) -> 'high_res_uss.ply'
2. Downsampled via FPS (4,096 points)     -> 'fps_4096.ply'
3. Direct Uniform Sample (4,096 points)   -> 'uss_4096.ply'
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg') # Headless
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from pathlib import Path
import trimesh

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.sampling import uniform_sampling, farthest_point_sampling
from src.thesis_style import (
    apply_thesis_style, FIGSIZE, CMAPS,
    PC_RED, PC_BLUE, ILLUSTRATION_LINES,
    make_illustration_fig,
)

# --- Configuration ---
OUTPUT_DIR = Path("results/29")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# ---------------------

def save_2d_metric_figure(fig, base_name: str):
    """Saves a 2D metric figure in PNG, PDF, and SVG formats."""
    fig.savefig(OUTPUT_DIR / f"{base_name}.png", dpi=300)
    fig.savefig(OUTPUT_DIR / f"{base_name}.pdf")
    fig.savefig(OUTPUT_DIR / f"{base_name}.svg")

def generate_3d_point_clouds():
    """Generates the 3D point cloud artifacts mentioned in the experiment description."""
    print("\n=== Generating 3D Point Clouds ===")
    
    # Path to specific model
    # category: 03001627, model: 1d6faeb6d77d1f2cf95cd8df6bebbc3a
    model_path = Path("data/ShapeNet/03001627/1d6faeb6d77d1f2cf95cd8df6bebbc3a/models/model_normalized.obj")
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return

    print(f"Loading mesh from {model_path}...")
    mesh = trimesh.load(model_path, force='mesh')
    
    # Handle Scene objects
    if isinstance(mesh, trimesh.Scene):
        if len(mesh.geometry) == 0:
             print("Error: Empty geometry")
             return
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    # 1. High-Res Uniform Sample (32,768 points)
    print("Generating High-Res Uniform Sample (32,768)...")
    p_high = uniform_sampling(mesh, n_points=32768)
    trimesh.PointCloud(p_high).export(OUTPUT_DIR / 'high_res_uss.ply')
    print(f"Saved {OUTPUT_DIR / 'high_res_uss.ply'}")

    # 2. Downsampled via FPS (4,096 points)
    print("Downsampling to 4,096 via FPS...")
    p_fps = farthest_point_sampling(p_high, n_points=4096)
    trimesh.PointCloud(p_fps).export(OUTPUT_DIR / 'fps_4096.ply')
    print(f"Saved {OUTPUT_DIR / 'fps_4096.ply'}")

    # 3. Direct Uniform Sample (4,096 points)
    print("Generating Direct Uniform Sample (4,096)...")
    p_uss_low = uniform_sampling(mesh, n_points=4096)
    trimesh.PointCloud(p_uss_low).export(OUTPUT_DIR / 'uss_4096.ply')
    print(f"Saved {OUTPUT_DIR / 'uss_4096.ply'}")

def visualize_2d_metrics():
    """Generates 2D schematic plots for Chamfer, EMD, and Hausdorff distance."""
    print("\n=== Generating 2D Metric Visualizations ===")
    apply_thesis_style()

    # 1. Setup Data
    np.random.seed(42) # Fixed seed
    N = 12
    
    # Generate P (Source) - Blue
    # Normal distribution around center
    P = np.random.rand(N, 2)
    
    # Generate Q (Target) - Red
    # Mostly similar to P but perturbed
    Q = P + np.random.normal(0, 0.15, size=(N, 2))
    Q = np.clip(Q, 0, 1) # Keep in bounds
    
    # Add Outlier to Q
    # We replace the last point with an outlier
    Q[-1] = [1.2, 1.2] # Needs to be visibly outside range [0,1]    
    # Swap P and Q (User request: Reverse target and other point cloud)
    # Now P has the outlier and Q is the clean reference
    P, Q = Q, P    
    # Style Configuration
    c_P = 'blue'
    c_Q = 'red'
    point_size = 300 # Increased from 80
    line_width_nn = 3.0 # For dashed nearest neighbor lines
    line_width_match = 4.0 # For EMD matching lines
    line_width_hausdorff = 5.0 # For Hausdorff max-min line
    
    # 2. Distance Matrix
    D = cdist(P, Q, metric='euclidean')
    
    # --- A. Chamfer Distance (P -> Q) ---
    # Shows that outlier in Q is ignored
    fig, ax = make_illustration_fig()
    cd_style = ILLUSTRATION_LINES["CD"]

    # Draw NN connections P -> Q
    mins_indices = np.argmin(D, axis=1) # index in Q for each P

    for i, idx_q in enumerate(mins_indices):
        p = P[i]
        q = Q[idx_q]
        ax.plot([p[0], q[0]], [p[1], q[1]],
                c=cd_style["color"], linestyle=cd_style["linestyle"],
                linewidth=cd_style["linewidth"], alpha=cd_style["alpha"], zorder=1)

    ax.scatter(P[:,0], P[:,1], c=c_P, s=point_size, label='P (Source)', zorder=3, linewidths=0)
    ax.scatter(Q[:,0], Q[:,1], c=c_Q, s=point_size, label='Q (Target)', zorder=3, linewidths=0)

    plt.tight_layout(pad=0.1)
    save_2d_metric_figure(fig, "2d_metric_chamfer")
    plt.close(fig)

    # --- B. Earth Mover's Distance (Matching) ---
    # Shows that outlier must be matched
    fig, ax = make_illustration_fig()
    emd_style = ILLUSTRATION_LINES["EMD"]

    row_ind, col_ind = linear_sum_assignment(D)

    for r, c in zip(row_ind, col_ind):
        p = P[r]
        q = Q[c]
        ax.plot([p[0], q[0]], [p[1], q[1]],
                c=emd_style["color"], linestyle=emd_style["linestyle"],
                linewidth=emd_style["linewidth"], alpha=emd_style["alpha"], zorder=1)

    ax.scatter(P[:,0], P[:,1], c=c_P, s=point_size, zorder=3, linewidths=0)
    ax.scatter(Q[:,0], Q[:,1], c=c_Q, s=point_size, zorder=3, linewidths=0)

    plt.tight_layout(pad=0.1)
    save_2d_metric_figure(fig, "2d_metric_emd")
    plt.close(fig)
    
    # --- C. Hausdorff ---
    # Max-Min
    fig, ax = make_illustration_fig()
    hd_max_style = ILLUSTRATION_LINES["HD_max"]
    hd_arc_style = ILLUSTRATION_LINES["HD_arc"]

    # Min distances for P->Q
    min_dists = np.min(D, axis=1) # dist values
    min_indices = np.argmin(D, axis=1) # indices in Q

    # Max of Mins
    max_idx_p = np.argmax(min_dists)
    max_idx_q = min_indices[max_idx_p]

    # Draw all NN faint (arc style: lighter color, dashed)
    for i, idx_q in enumerate(min_indices):
        p = P[i]
        q = Q[idx_q]
        ax.plot([p[0], q[0]], [p[1], q[1]],
                c=hd_arc_style["color"], linestyle=hd_arc_style["linestyle"],
                alpha=0.5, linewidth=hd_arc_style["linewidth"], zorder=1)

    # Draw Max-Min Strong
    p_max = P[max_idx_p]
    q_max = Q[max_idx_q]
    ax.plot([p_max[0], q_max[0]], [p_max[1], q_max[1]],
            c=hd_max_style["color"], linestyle=hd_max_style["linestyle"],
            linewidth=hd_max_style["linewidth"], alpha=hd_max_style["alpha"], zorder=2)

    # Draw Circle around P_max
    radius = min_dists[max_idx_p]
    circle = plt.Circle((p_max[0], p_max[1]), radius,
                         color=hd_arc_style["color"], fill=False,
                         linestyle=hd_arc_style["linestyle"],
                         alpha=hd_arc_style["alpha"], linewidth=hd_arc_style["linewidth"],
                         zorder=0)
    ax.add_artist(circle)

    ax.scatter(P[:,0], P[:,1], c=c_P, s=point_size, zorder=3, linewidths=0)
    ax.scatter(Q[:,0], Q[:,1], c=c_Q, s=point_size, zorder=3, linewidths=0)

    plt.tight_layout(pad=0.1)
    save_2d_metric_figure(fig, "2d_metric_hausdorff")
    plt.close(fig)

    # --- D. APML Soft Connections (Sinkhorn) ---
    tau = 0.05
    K = np.exp(-D / tau)
    
    # Sinkhorn Iterations (Bistochastic Normalization)
    # Goal: P_mat rows sum to 1 AND columns sum to 1
    u = np.ones(N)
    v = np.ones(N)
    
    for _ in range(100):
        # Update u (rows)
        u = 1.0 / (K @ v)
        # Update v (cols)
        v = 1.0 / (K.T @ u)
        
    P_mat = np.diag(u) @ K @ np.diag(v)
    
    fig, ax = make_illustration_fig()

    # Color + linewidth interpolated by normalized weight (thesis_style Section 9)
    apml_strong = np.array(matplotlib.colors.to_rgb(ILLUSTRATION_LINES["APML_strong"]))
    apml_weak   = np.array(matplotlib.colors.to_rgb(ILLUSTRATION_LINES["APML_weak"]))
    lw_max = ILLUSTRATION_LINES["APML_lw_max"]
    lw_min = ILLUSTRATION_LINES["APML_lw_min"]
    w_max = P_mat.max()

    # Draw soft connections — skip extremely faint lines for performance
    for i in range(len(P)):
        for j in range(len(Q)):
            weight = P_mat[i, j]
            if weight > 0.001:
                t = weight / w_max
                color = (1 - t) * apml_weak + t * apml_strong
                lw = lw_min + t * (lw_max - lw_min)
                p = P[i]
                q = Q[j]
                ax.plot([p[0], q[0]], [p[1], q[1]], c=color, linestyle='-',
                        alpha=t, linewidth=lw, zorder=1)

    ax.scatter(P[:,0], P[:,1], c=c_P, s=point_size, zorder=3, linewidths=0, label='P (Source)')
    ax.scatter(Q[:,0], Q[:,1], c=c_Q, s=point_size, zorder=3, linewidths=0, label='Q (Target)')

    plt.tight_layout(pad=0.1)
    save_2d_metric_figure(fig, "2d_metric_apml_connections")
    plt.close(fig)

    # --- E. APML Matrix Heatmap ---
    fig_mat, ax_mat = plt.subplots(figsize=FIGSIZE["matrix"])
    im = ax_mat.imshow(P_mat, cmap=CMAPS["assignment_matrix"], aspect='equal', vmin=0, vmax=1)
    ax_mat.grid(False)
    for spine in ax_mat.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("black")
        spine.set_linewidth(1.2)

    ax_mat.set_xlabel("Target Points (Q)", fontsize=22)
    ax_mat.set_ylabel("Source Points (P)", fontsize=22)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax_mat)
    cbar.ax.tick_params(labelsize=11)

    plt.tight_layout(pad=0.1)
    save_2d_metric_figure(fig_mat, "2d_metric_apml_matrix")
    plt.close(fig_mat)

    print(f"2D Metrics graphics saved to {os.path.abspath(OUTPUT_DIR)}")

def main():
    print("=== Experiment 29: Graphics Generation ===")
    
    # Generate 3D Point Clouds
    generate_3d_point_clouds()
    
    # Generate 2D Visualizations
    visualize_2d_metrics()

if __name__ == "__main__":
    main()
