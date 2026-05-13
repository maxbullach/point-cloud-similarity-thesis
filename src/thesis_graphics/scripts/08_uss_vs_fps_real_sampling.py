# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Thesis Graphics: USS vs FPS from Real ShapeNet Mesh

Creates a side-by-side comparison of:
1) 4096-point USS sample from a real ShapeNet mesh
2) 4096-point FPS sample from an 8x USS pool (32768 points)

Output: vector PDF for resolution-independent thesis inclusion.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sampling import farthest_point_sampling, uniform_sampling
from thesis_style import apply_thesis_style, save_figure


SHAPENET_ROOT = PROJECT_ROOT / "data" / "ShapeNet"
PLOTS_DIR = PROJECT_ROOT / "src" / "thesis_graphics" / "images"

TARGET_POINTS = 4096
OVERSAMPLE_RATIO = 8
POOL_POINTS = TARGET_POINTS * OVERSAMPLE_RATIO

LABEL_FONTSIZE = 14


def resolve_chair_mesh() -> Path:
    """Prefer a chair mesh, then fall back to any available ShapeNet mesh."""
    chair_matches = sorted(SHAPENET_ROOT.glob("**/03001627/**/models/model_normalized.obj"))
    if chair_matches:
        return chair_matches[0]

    any_matches = sorted(SHAPENET_ROOT.glob("**/models/model_normalized.obj"))
    if any_matches:
        return any_matches[0]

    raise FileNotFoundError(
        "No ShapeNet mesh found under data/ShapeNet (expected model_normalized.obj files)."
    )


def set_equal_3d_axes(ax: plt.Axes, points: np.ndarray, zoom: float = 0.82) -> None:
    """Set equal scale on x/y/z to avoid geometric distortion and add slight zoom."""
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = (mins + maxs) / 2.0
    half = (np.max(maxs - mins) / 2.0) * zoom

    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)


def build_samples(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """Generate USS-4096 and FPS-4096-from-USS-32768 samples."""
    np.random.seed(42)
    uss_points = uniform_sampling(mesh, n_points=TARGET_POINTS)

    np.random.seed(42)
    uss_pool = uniform_sampling(mesh, n_points=POOL_POINTS)
    fps_points = farthest_point_sampling(uss_pool, n_points=TARGET_POINTS)
    return uss_points, fps_points


def make_figure(uss_points: np.ndarray, fps_points: np.ndarray) -> plt.Figure:
    """Render side-by-side sampling comparison with labels below each cloud."""
    fig = plt.figure(figsize=(10, 6), dpi=300)
    ax_left = fig.add_subplot(1, 2, 1, projection="3d")
    ax_right = fig.add_subplot(1, 2, 2, projection="3d")

    dot_color = "#222222"

    ax_left.scatter(
        uss_points[:, 0],
        uss_points[:, 1],
        uss_points[:, 2],
        s=1.6,
        c=dot_color,
        alpha=0.95,
        edgecolors="none",
    )
    set_equal_3d_axes(ax_left, uss_points)
    ax_left.view_init(elev=-60, azim=90)
    ax_left.axis("off")
    ax_left.text2D(
        0.5,
        -0.10,
        "4096; USS",
        transform=ax_left.transAxes,
        ha="center",
        va="top",
        fontsize=LABEL_FONTSIZE,
        color="#111111",
    )

    ax_right.scatter(
        fps_points[:, 0],
        fps_points[:, 1],
        fps_points[:, 2],
        s=1.6,
        c=dot_color,
        alpha=0.95,
        edgecolors="none",
    )
    set_equal_3d_axes(ax_right, fps_points)
    ax_right.view_init(elev=-60, azim=90)
    ax_right.axis("off")
    ax_right.text2D(
        0.5,
        -0.10,
        "4096; FPS",
        transform=ax_right.transAxes,
        ha="center",
        va="top",
        fontsize=LABEL_FONTSIZE,
        color="#111111",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.18, wspace=0.01)
    return fig


def main() -> None:
    apply_thesis_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    mesh_path = resolve_chair_mesh()
    mesh = trimesh.load(mesh_path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        if len(mesh.geometry) == 0:
            raise ValueError(f"Mesh scene is empty: {mesh_path}")
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    uss_points, fps_points = build_samples(mesh)
    fig = make_figure(uss_points, fps_points)
    save_figure(fig, str(PLOTS_DIR / "06_uss_vs_fps_real"), fmt="pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()