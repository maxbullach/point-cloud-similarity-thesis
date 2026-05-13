# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Thesis Graphics: Chapter 2 - CD Weakness Illustration

Generates a single 2D schematic that shows how Chamfer Distance can be
structurally forgiving when one part of a shape is missing.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from thesis_style import (
    PC_BLUE,
    PC_RED,
    ILLUSTRATION_LINES,
    apply_thesis_style,
    make_illustration_fig,
    save_figure,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
PLOTS_DIR = PROJECT_ROOT / "src" / "thesis_graphics" / "images"


def make_stool_points(include_front_leg: bool, offset: tuple[float, float]) -> np.ndarray:
    """Build a simple 2D side-view chair point cloud."""
    ox, oy = offset

    backrest_y = np.linspace(0.15, 1.15, 12)
    backrest_x = np.full_like(backrest_y, 0.0)

    seat_x = np.linspace(0.0, 1.2, 14)
    seat_y = np.full_like(seat_x, 0.0)

    rear_leg_y = np.linspace(-1.0, 0.0, 7)
    rear_leg_x = np.full_like(rear_leg_y, 0.0)

    pieces = [
        np.column_stack([backrest_x, backrest_y]),
        np.column_stack([seat_x, seat_y]),
        np.column_stack([rear_leg_x, rear_leg_y]),
    ]

    if include_front_leg:
        front_leg_y = np.linspace(-1.0, 0.0, 7)
        front_leg_x = np.full_like(front_leg_y, 1.2)
        pieces.append(np.column_stack([front_leg_x, front_leg_y]))

    point_cloud = np.vstack(pieces)
    point_cloud[:, 0] += ox
    point_cloud[:, 1] += oy
    return point_cloud


def plot_cd_weaknesses() -> None:
    """Render the Chamfer Distance weakness illustration."""
    fig, ax = make_illustration_fig()

    source_p = make_stool_points(include_front_leg=False, offset=(0.0, 0.0))
    target_q = make_stool_points(include_front_leg=True, offset=(0.2, 0.2))

    distances = cdist(target_q, source_p)
    nearest_indices = np.argmin(distances, axis=1)

    line_style = ILLUSTRATION_LINES["CD"]
    for target_point, source_index in zip(target_q, nearest_indices):
        source_point = source_p[source_index]
        ax.plot(
            [target_point[0], source_point[0]],
            [target_point[1], source_point[1]],
            color=line_style["color"],
            linestyle=line_style["linestyle"],
            linewidth=line_style["linewidth"],
            alpha=line_style["alpha"],
            zorder=1,
        )

    ax.scatter(
        source_p[:, 0],
        source_p[:, 1],
        color=PC_RED,
        zorder=3,
        s=100,
        edgecolors="none",
    )
    ax.scatter(
        target_q[:, 0],
        target_q[:, 1],
        color=PC_BLUE,
        zorder=3,
        s=100,
        edgecolors="none",
    )

    ax.set_xlim(-0.3, 1.75)
    ax.set_ylim(-1.35, 1.65)
    ax.set_aspect("equal")
    ax.axis("off")

    save_figure(fig, str(PLOTS_DIR / "01_cd_weakness"), fmt="pdf")


def main() -> None:
    apply_thesis_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_cd_weaknesses()


if __name__ == "__main__":
    main()
