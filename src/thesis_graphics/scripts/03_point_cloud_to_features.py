# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Thesis Graphics: Chapter 2 - Point Cloud to Features Visualization

Generates a 2-subplot figure showing:
1. LEFT: Real 3D point cloud (4096 points) loaded from ShapeNet
2. MIDDLE: Arrow connecting the point cloud to the feature vector
3. RIGHT: Visualization of a 1024-dimensional feature vector as a vertical array
"""

import glob
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

from thesis_style import (
    MODEL_COLORS,
    apply_thesis_style,
    make_illustration_fig,
    save_figure,
)
PLOTS_DIR = PROJECT_ROOT / "src" / "thesis_graphics" / "images"
DATA_ROOT = PROJECT_ROOT / "data"


def find_point_cloud() -> np.ndarray:
    """Dynamically search for a ShapeNet point cloud file and load it."""
    # Search in ShapeNet_4096_FPS directories
    search_patterns = [
        str(DATA_ROOT / "ShapeNet_4096_FPS" / "**" / "*.npy"),
        str(DATA_ROOT / "ShapeNet_4096_FPS_with_estimated_normals" / "**" / "*.npy"),
        str(DATA_ROOT / "ShapeNet_4096_FPS_rotated" / "**" / "*.npy"),
        str(DATA_ROOT / "ShapeNet_4096_FPS_shifted" / "**" / "*.npy"),
        str(DATA_ROOT / "ShapeNet_4096_FPS_jittered" / "**" / "*.npy"),
    ]

    for pattern in search_patterns:
        files = glob.glob(pattern, recursive=True)
        if files:
            # Load the first valid file with shape (4096, 3)
            for file_path in sorted(files)[:5]:  # Try first 5 files
                try:
                    data = np.load(file_path)
                    if data.shape == (4096, 3):
                        print(f"Loaded point cloud from: {file_path}")
                        return data
                except Exception as e:
                    print(f"Failed to load {file_path}: {e}")
                    continue

    raise FileNotFoundError(
        "Could not find any valid ShapeNet point cloud file with shape (4096, 3)"
    )


def plot_point_cloud_to_features() -> None:
    """Render the point cloud to features visualization."""
    # Load real point cloud
    point_cloud = find_point_cloud()

    # Create figure with 2 subplots (1 row, 2 columns)
    fig = plt.figure(figsize=(10, 5), dpi=100)
    ax_cloud = fig.add_subplot(121, projection="3d")
    ax_vector = fig.add_subplot(122)

    pointnet_color_hex = MODEL_COLORS["PointNet++"]
    # Convert hex to RGB tuple
    pointnet_color_rgb = mcolors.hex2color(pointnet_color_hex)

    # ===== LEFT SUBPLOT: 3D POINT CLOUD =====
    ax_cloud.scatter(
        point_cloud[:, 0],
        point_cloud[:, 1],
        point_cloud[:, 2],
        c=pointnet_color_hex,
        s=0.5,
        alpha=0.8,
        edgecolors="none",
    )

    # Enforce equal aspect ratio for 3D
    max_range = (
        np.array(
            [
                point_cloud[:, 0].max() - point_cloud[:, 0].min(),
                point_cloud[:, 1].max() - point_cloud[:, 1].min(),
                point_cloud[:, 2].max() - point_cloud[:, 2].min(),
            ]
        ).max()
        / 2.0
    )

    mid_x = (point_cloud[:, 0].max() + point_cloud[:, 0].min()) * 0.5
    mid_y = (point_cloud[:, 1].max() + point_cloud[:, 1].min()) * 0.5
    mid_z = (point_cloud[:, 2].max() + point_cloud[:, 2].min()) * 0.5

    ax_cloud.set_xlim(mid_x - max_range, mid_x + max_range)
    ax_cloud.set_ylim(mid_y - max_range, mid_y + max_range)
    ax_cloud.set_zlim(mid_z - max_range, mid_z + max_range)

    ax_cloud.axis("off")

    # Place "N = 4096" below the point cloud (at similar height as 1024-dim)
    ax_cloud.text2D(
        0.5,
        0.05,
        "N = 4096",
        transform=ax_cloud.transAxes,
        fontsize=10,
        color="black",
        ha="center",
        va="top",
    )

    # ===== RIGHT SUBPLOT: FEATURE VECTOR VISUALIZATION =====
    ax_vector.axis("off")
    ax_vector.set_xlim(0, 10)
    ax_vector.set_ylim(0, 10)

    # Draw left bracket [
    bracket_x = 2.0
    bracket_y_top = 8.5
    bracket_y_bottom = 1.5
    bracket_width = 0.3
    ax_vector.plot(
        [bracket_x + bracket_width, bracket_x, bracket_x],
        [bracket_y_top, bracket_y_top, bracket_y_bottom],
        color="black",
        linewidth=2,
    )
    ax_vector.plot(
        [bracket_x, bracket_x + bracket_width],
        [bracket_y_bottom, bracket_y_bottom],
        color="black",
        linewidth=2,
    )

    # Draw right bracket ]
    bracket_x_right = 7.0
    ax_vector.plot(
        [bracket_x_right - bracket_width, bracket_x_right, bracket_x_right],
        [bracket_y_top, bracket_y_top, bracket_y_bottom],
        color="black",
        linewidth=2,
    )
    ax_vector.plot(
        [bracket_x_right, bracket_x_right - bracket_width],
        [bracket_y_bottom, bracket_y_bottom],
        color="black",
        linewidth=2,
    )

    # Draw colored squares inside brackets
    square_size = 0.25
    square_x = (bracket_x + bracket_x_right) / 2 - square_size / 2
    spacing = 1.0

    # Top 4 squares
    for i in range(4):
        y_pos = bracket_y_top - i * spacing
        alpha_val = 0.3 + (0.7 * (i / 3))  # Varying alpha
        color_rgba = (*pointnet_color_rgb, alpha_val)
        rect = Rectangle(
            (square_x, y_pos - square_size),
            square_size,
            square_size,
            facecolor=color_rgba,
            edgecolor="black",
            linewidth=1,
        )
        ax_vector.add_patch(rect)

    # Ellipsis (...) in the middle
    ellipsis_y = bracket_y_top - 4.5 * spacing
    ax_vector.text(
        (bracket_x + bracket_x_right) / 2,
        ellipsis_y,
        "•••",
        fontsize=12,
        ha="center",
        va="center",
        color="black",
    )

    # Bottom 3 squares
    for i in range(3):
        y_pos = bracket_y_bottom + (2 - i) * spacing
        alpha_val = 0.3 + (0.7 * (i / 2))
        color_rgba = (*pointnet_color_rgb, alpha_val)
        rect = Rectangle(
            (square_x, y_pos - square_size),
            square_size,
            square_size,
            facecolor=color_rgba,
            edgecolor="black",
            linewidth=1,
        )
        ax_vector.add_patch(rect)

    # Write "1024-dim" below the closing bracket
    dim_text_x = (bracket_x + bracket_x_right) / 2
    dim_text_y = bracket_y_bottom - 1.0
    ax_vector.text(
        dim_text_x,
        dim_text_y,
        "1024-dim",
        fontsize=10,
        ha="center",
        va="top",
        color="black",
    )

    # ===== DRAW ARROW IN FIGURE COORDINATES =====
    # Large arrow from right edge of 3D plot to left edge of vector plot
    # In figure coordinates, centered vertically, positioned to the left
    arrow = FancyArrowPatch(
        (0.42, 0.5),  # Start at right-center of left subplot
        (0.56, 0.5),  # End at left-center of right subplot
        arrowstyle="->",
        mutation_scale=40,
        color="#888888",
        linewidth=6,
        transform=fig.transFigure,
        zorder=10,
    )
    fig.patches.append(arrow)

    # Apply thesis style and save
    apply_thesis_style()
    save_figure(fig, str(PLOTS_DIR / "03_point_cloud_to_features"), fmt="pdf")
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_point_cloud_to_features()


if __name__ == "__main__":
    main()
